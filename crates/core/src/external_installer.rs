use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use serde_json::json;

use crate::{
    CoreError, CoreResult, Pixal3dCudaRuntimeManager,
    command_env::{inherited, isolated_command, network_variables, path_with},
    external_generation::{
        ExternalProfile, TRELLIS_CHECKPOINTS, TRELLIS_TEXT_CUDA_ID, TRELLIS_TEXT_MLX_ID,
        TRELLIS_TEXT_MODEL_FILES, TRIPOSG_CUDA_FILES,
    },
    huggingface_access::{DINO_REVISION, HuggingFaceAccess, check_model_access},
    huggingface_download::DINO_REPO,
    job_execution::JobExecution,
    lato2,
    model_environment::ModelEnvironment,
    model_storage::{
        managed_directory, remove_managed_directories, weight_matches_sha, write_atomically,
    },
};

const OWNER_FILE: &str = ".meshharbor-managed";
/// Names the source that a finished checkout holds.
const CHECKOUT_RECORD: &str = ".git/meshharbor-checkout";
const IMAGE_REPO: &str = "microsoft/TRELLIS-image-large";
const IMAGE_REVISION: &str = "25e0d31ffbebe4b5a97464dd851910efc3002d96";
const TRIPOSG_PORT: &str = "src/mlx_agent/resources/ports/mlx-3d";
const UTILS3D: &str =
    "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8";
const FLEXICUBES: &str = "815e075a2a400d06c48d94c347674344ed6ae5c5";
const LATO_DINO_REVISION: &str = "7764ea0f912e53c92e82eb78a2a1631e92725fc8";
const LATO_DINO_SHA256: &str = "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51";
const LATO_DINO_URL: &str =
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth";
const LATO_OVOXEL_REVISION: &str = "75fbf0183001ed9876c8dbb35de6b68552ee08bd";

struct Snapshot {
    repo: &'static str,
    revision: &'static str,
    directory: &'static str,
    files: Vec<String>,
}

impl Snapshot {
    fn new(
        repo: &'static str,
        revision: &'static str,
        directory: &'static str,
        files: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            repo,
            revision,
            directory,
            files: files.into_iter().map(Into::into).collect(),
        }
    }
}

fn snapshots(id: &str) -> Vec<Snapshot> {
    match id {
        lato2::LATO2_IMAGE_BACKEND | lato2::LATO2_MLX_BACKEND => vec![
            Snapshot::new(
                "0x4c48/LATO.2",
                "c6d7893da011f279325d81d63ac30820f6706f80",
                "lato2",
                lato2::CHECKPOINTS,
            ),
            Snapshot::new(IMAGE_REPO, IMAGE_REVISION, "trellis", lato2::TRELLIS_FILES),
            Snapshot::new(
                "ZhengPeng7/BiRefNet",
                "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
                "rembg/BiRefNet",
                lato2::BIREFNET_FILES,
            ),
        ],
        TRELLIS_TEXT_MLX_ID | TRELLIS_TEXT_CUDA_ID => [
            (
                "microsoft/TRELLIS-text-large",
                "4aad9f4a110329a410974d7f41ce5333a9a1fc87",
                "model",
            ),
            (IMAGE_REPO, IMAGE_REVISION, "decoders"),
            (
                "openai/clip-vit-large-patch14",
                "32bd64288804d66eefd0ccbe215aa642df71cc41",
                "clip",
            ),
        ]
        .into_iter()
        .map(|(repo, revision, directory)| {
            Snapshot::new(
                repo,
                revision,
                directory,
                TRELLIS_TEXT_MODEL_FILES.iter().filter_map(|file| {
                    let (parent, name) = file.split_once('/')?;
                    (parent == directory).then_some(name)
                }),
            )
        })
        .collect(),
        "trellis2-mlx" | "trellis2-cuda" => {
            let (shared, own) = TRELLIS_CHECKPOINTS
                .iter()
                .copied()
                .partition::<Vec<_>, _>(|name| name.starts_with("microsoft/"));
            let files = |names: Vec<&'static str>| {
                names.into_iter().flat_map(|name| {
                    let name = name
                        .strip_prefix("microsoft/TRELLIS-image-large/")
                        .unwrap_or(name);
                    [format!("{name}.json"), format!("{name}.safetensors")]
                })
            };
            vec![
                Snapshot::new(
                    "microsoft/TRELLIS.2-4B",
                    "af44b45f2e35a493886929c6d786e563ec68364d",
                    "model",
                    std::iter::once("pipeline.json".into()).chain(files(own)),
                ),
                Snapshot::new(
                    IMAGE_REPO,
                    IMAGE_REVISION,
                    "model/microsoft/TRELLIS-image-large",
                    files(shared),
                ),
                Snapshot::new(
                    DINO_REPO,
                    DINO_REVISION,
                    "dinov3",
                    ["config.json", "model.safetensors"],
                ),
            ]
        }
        "triposg-mlx" | "triposg-cuda" => vec![Snapshot::new(
            "VAST-AI/TripoSG",
            "2c1c516d22d58db486a058d98d31bb6177344e06",
            if id == "triposg-mlx" {
                "original"
            } else {
                "model"
            },
            TRIPOSG_CUDA_FILES.iter().copied(),
        )],
        _ => unreachable!("only catalog profiles have installers"),
    }
}

impl ExternalProfile {
    fn managed_relative(&self) -> String {
        format!("runtimes/{}-managed", self.id)
    }

    pub(crate) fn managed_root(&self, root: &Path) -> PathBuf {
        root.join(self.managed_relative())
    }

    pub(crate) fn check_owner(&self, root: &Path) -> CoreResult<bool> {
        if !managed_directory(root, &self.managed_relative())? {
            return Ok(false);
        }
        let marker = self.managed_root(root).join(OWNER_FILE);
        if !marker
            .symlink_metadata()
            .is_ok_and(|entry| entry.is_file() && entry.len() == self.id.len() as u64)
            || fs::read(&marker)? != self.id.as_bytes()
        {
            return Err(CoreError::OperationUnavailable(format!(
                "{} is not owned by MeshHarbor. Move it aside before installing.",
                self.managed_root(root).display()
            )));
        }
        Ok(true)
    }

    fn removable_paths(&self) -> [String; 2] {
        let relative = self.managed_relative();
        [
            format!("{relative}/weights"),
            format!("{relative}/home/.cache/huggingface/xet"),
        ]
    }

    pub(crate) fn removable_model_files(&self, root: &Path) -> CoreResult<bool> {
        if !self.check_owner(root)? {
            return Ok(false);
        }
        let mut present = false;
        for path in self.removable_paths() {
            present |= managed_directory(root, &path)?;
        }
        Ok(present)
    }

    pub(crate) fn remove_models(&self, root: &Path) -> CoreResult<()> {
        if self.check_owner(root)? {
            let paths = self.removable_paths();
            remove_managed_directories(root, &paths.each_ref().map(String::as_str))?;
        }
        Ok(())
    }

    /// Bring the source and the Python environment to this version's pins.
    fn prepare_environment(
        &self,
        root: &Path,
        installer: &Installer<'_>,
        python_version: &str,
    ) -> CoreResult<()> {
        let (runtime, execution) = (installer.runtime, installer.execution);
        execution.stage("prepare_source")?;
        installer.checkout(
            &runtime.join("source"),
            self.repository,
            self.revision,
            matches!(
                self.id,
                "trellis2-mlx" | "trellis2-cuda" | TRELLIS_TEXT_CUDA_ID
            ),
        )?;
        if self.id == TRELLIS_TEXT_MLX_ID {
            installer.checkout(
                &runtime.join("source/flexicubes"),
                "https://github.com/MaxtirError/FlexiCubes",
                FLEXICUBES,
                false,
            )?;
        }
        if self.id == lato2::LATO2_IMAGE_BACKEND {
            managed_directory(root, &format!("{}/voxel-source", self.managed_relative()))?;
            installer.checkout(
                &runtime.join("voxel-source"),
                "https://github.com/microsoft/TRELLIS.2",
                LATO_OVOXEL_REVISION,
                false,
            )?;
            installer.checkout(
                &runtime.join("voxel-source/o-voxel/third_party/eigen"),
                "https://gitlab.com/libeigen/eigen.git",
                "21e4582d1739107337a03460c81412981130373e",
                false,
            )?;
        }
        // Checkouts replace the source only when they are complete, so a working
        // installation stays usable until its packages start to change.
        self.environment_marker(runtime).install(
            execution,
            || {
                execution.stage("install_dependencies")?;
                installer.venv(&runtime.join(".venv"), python_version)?;
                installer.install_dependencies(self.id)
            },
            |()| {
                execution.stage("verify_environment")?;
                installer.verify(self.id)
            },
        )
    }

    pub(crate) fn install(
        &self,
        root: &Path,
        execution: JobExecution<'_>,
    ) -> CoreResult<serde_json::Value> {
        if !self.host_supported()
            || (self.id.ends_with("-cuda")
                && !Pixal3dCudaRuntimeManager::new(root).host_supported())
        {
            return Err(CoreError::OperationUnavailable(format!(
                "{} is not supported on this host.",
                self.accelerator
            )));
        }
        let root = fs::canonicalize(root)?;
        let runtime = self.managed_root(&root);
        execution.stage("prepare_runtime")?;
        if !self.check_owner(&root)? {
            fs::create_dir_all(root.join("runtimes"))?;
            fs::create_dir(&runtime)?;
            fs::write(runtime.join(OWNER_FILE), self.id)?;
        }
        self.removable_model_files(&root)?;
        for directory in ["source", ".venv", "home", "uv-cache"] {
            managed_directory(&root, &format!("{}/{directory}", self.managed_relative()))?;
        }
        fs::create_dir_all(runtime.join("home"))?;
        let environment = ModelEnvironment::require(&root)?;
        let installer = Installer::new(&runtime, &environment, execution);
        let version = if matches!(
            self.id,
            "triposg-mlx" | TRELLIS_TEXT_MLX_ID | lato2::LATO2_MLX_BACKEND
        ) {
            "3.12"
        } else {
            "3.10"
        };
        let token = crate::Pixal3dProfile::for_accelerator(self.id).hf_token(&root);
        if self.needs_dinov3() {
            execution.stage("check_model_access")?;
            let mut command = installer.command(environment.hf_python());
            command.env("HF_TOKEN_PATH", &token);
            match check_model_access(command)? {
                HuggingFaceAccess::Verified => {}
                HuggingFaceAccess::NotConnected => return Err(CoreError::OperationUnavailable(
                    "Sign in under Studio → Settings → Connections before installing TRELLIS.2.".into(),
                )),
                HuggingFaceAccess::AccessDenied => return Err(CoreError::OperationUnavailable(
                    "Request access to DINOv3 on Hugging Face with the connected account, then retry.".into(),
                )),
            }
        }
        self.prepare_environment(&root, &installer, version)?;
        execution.stage("download_models")?;
        let weights = runtime.join("weights");
        if lato2::is_backend(self.id) {
            for directory in [
                "weights/dinov2",
                "weights/dinov2/checkpoints",
                "weights/dinov2/facebookresearch_dinov2_main",
            ] {
                managed_directory(&root, &format!("{}/{directory}", self.managed_relative()))?;
            }
            installer.install_lato_dino(&weights.join("dinov2"))?;
        }
        let shared_cache = crate::huggingface_download::shared_hub_cache();
        managed_directory(
            &root,
            &format!("{}/home/.cache/huggingface", self.managed_relative()),
        )?;
        let model_files_present = || {
            self.required_model_files().iter().all(|file| {
                weights
                    .join(file)
                    .metadata()
                    .is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
            })
        };
        for snapshot in snapshots(self.id)
            .into_iter()
            .filter(|_| self.id != "triposg-mlx" || !model_files_present())
        {
            let destination = weights.join(snapshot.directory);
            let missing = crate::huggingface_download::link_snapshot_files(
                &runtime,
                &destination,
                shared_cache.as_deref(),
                (snapshot.repo, snapshot.revision),
                &snapshot.files,
                false,
                execution,
            )?;
            if missing.is_empty() {
                continue;
            }
            let mut command = installer.network_command(environment.hf_cli());
            command
                .env("HF_TOKEN_PATH", &token)
                .args(["download", snapshot.repo, "--revision", snapshot.revision])
                .args(missing)
                .arg("--local-dir")
                .arg(destination);
            execution.visible(command, "Could not download pinned model files")?;
        }
        if self.id == "triposg-mlx" && !model_files_present() {
            execution.stage("convert_models")?;
            remove_managed_directories(
                &root,
                &[&format!("{}/weights/model", self.managed_relative())],
            )?;
            let mut command = installer.command(runtime.join(".venv/bin/python"));
            command
                .args(["-I", "-B"])
                .arg(
                    runtime
                        .join("source")
                        .join(TRIPOSG_PORT)
                        .join("triposg/convert.py"),
                )
                .arg("--hf-path")
                .arg(weights.join("original"))
                .arg("--mlx-path")
                .arg(weights.join("model"));
            execution.visible(command, "TripoSG MLX weight conversion failed")?;
        }
        if self.id == "triposg-mlx" {
            remove_managed_directories(
                &root,
                &[&format!("{}/weights/original", self.managed_relative())],
            )?;
        }
        execution.stage("verify_models")?;
        for file in self.required_model_files() {
            if !weights
                .join(&file)
                .metadata()
                .is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
            {
                return Err(CoreError::OperationUnavailable(format!(
                    "Model installation did not produce {file}."
                )));
            }
        }
        let activation = json!({"source_revision": self.revision, "authorized_local_use": true});
        write_atomically(
            &runtime.join("activate.json"),
            activation.to_string().as_bytes(),
        )?;
        Ok(json!({"backend_id": self.id, "status": "ready", "runtime_root": runtime}))
    }
}

/// A private directory beside a checkout, removed when the attempt ends.
struct StagedCheckout(PathBuf);

impl StagedCheckout {
    fn create(path: &Path) -> CoreResult<Self> {
        let parent = path.parent().expect("checkout inside a managed runtime");
        let name = path.file_name().expect("named checkout").to_string_lossy();
        let prefix = format!(".{name}-checkout-");
        fs::create_dir_all(parent)?;
        // An attempt that was killed could not remove its own directory.
        for entry in fs::read_dir(parent)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with(&prefix)
                && entry.file_type()?.is_dir()
            {
                fs::remove_dir_all(entry.path())?;
            }
        }
        let staged = Self(parent.join(format!("{prefix}{}", uuid::Uuid::new_v4())));
        fs::create_dir(&staged.0)?;
        Ok(staged)
    }
}

impl Drop for StagedCheckout {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) struct Installer<'a> {
    pub(crate) runtime: &'a Path,
    environment: &'a ModelEnvironment,
    pub(crate) execution: JobExecution<'a>,
}

impl<'a> Installer<'a> {
    pub(crate) fn new(
        runtime: &'a Path,
        environment: &'a ModelEnvironment,
        execution: JobExecution<'a>,
    ) -> Self {
        Self {
            runtime,
            environment,
            execution,
        }
    }

    pub(crate) fn command(&self, program: impl AsRef<std::ffi::OsStr>) -> Command {
        let home = self.runtime.join("home");
        let mut command = isolated_command(program);
        command
            .current_dir(self.runtime)
            .stdin(Stdio::null())
            .env("PATH", path_with([self.runtime.join(".venv/bin")]))
            .env("HOME", &home)
            .env("UV_NO_CONFIG", "1")
            .env("UV_PYTHON_DOWNLOADS", "never")
            .env("UV_CACHE_DIR", self.runtime.join("uv-cache"))
            .env("HF_HOME", home.join(".cache/huggingface"))
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("HF_HUB_DISABLE_UPDATE_CHECK", "1")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_TERMINAL_PROMPT", "0")
            .envs(inherited(&[
                "CUDA_HOME",
                "CUDA_VISIBLE_DEVICES",
                "TORCH_CUDA_ARCH_LIST",
                "SDKROOT",
                "DEVELOPER_DIR",
            ]));
        command
    }

    /// A command that downloads something, so it also needs the proxy settings.
    fn network_command(&self, program: impl AsRef<std::ffi::OsStr>) -> Command {
        let mut command = self.command(program);
        command.envs(network_variables());
        command
    }

    /// Put a pinned source revision at `path`. The checkout is prepared beside
    /// it and moved into place when complete, so an interrupted attempt leaves
    /// neither Git locks nor a partial tree for the next one.
    pub(crate) fn checkout(
        &self,
        path: &Path,
        repo: &str,
        revision: &str,
        submodules: bool,
    ) -> CoreResult<()> {
        let record = format!("{repo}\n{revision}\nsubmodules={submodules}\n");
        let previous = match path.symlink_metadata() {
            Ok(entry) if entry.is_dir() => {
                if fs::read(path.join(CHECKOUT_RECORD))
                    .is_ok_and(|found| found == record.as_bytes())
                {
                    return Ok(());
                }
                true
            }
            Ok(_) => {
                return Err(CoreError::OperationUnavailable(format!(
                    "The pinned source path is not a local directory: {}",
                    path.display()
                )));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(error.into()),
        };
        let staged = StagedCheckout::create(path)?;
        let source = staged.0.join("new");
        let mut init = self.command("git");
        init.arg("init").arg(&source);
        self.execution
            .visible(init, "Could not prepare pinned source checkout")?;
        let git = || {
            let mut command = self.network_command("git");
            command.arg("-C").arg(&source).args([
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "protocol.file.allow=never",
                // Background maintenance would outlive this command.
                "-c",
                "gc.auto=0",
                "-c",
                "maintenance.auto=false",
            ]);
            command
        };
        let mut fetch = git();
        fetch.args(["fetch", "--depth=1", repo, revision]);
        self.execution
            .visible(fetch, "Could not fetch pinned source revision")?;
        let mut checkout = git();
        checkout.args(["checkout", "--detach", revision]);
        self.execution
            .visible(checkout, "Could not check out pinned source revision")?;
        if submodules {
            let mut update = git();
            update.args([
                "-c",
                &format!("remote.origin.url={repo}"),
                "submodule",
                "update",
                "--init",
                "--recursive",
                "--depth",
                "1",
            ]);
            self.execution
                .visible(update, "Could not prepare pinned source submodules")?;
        }
        fs::write(source.join(CHECKOUT_RECORD), record)?;
        if previous {
            fs::rename(path, staged.0.join("old"))?;
        }
        fs::rename(source, path)?;
        Ok(())
    }

    pub(crate) fn venv(&self, destination: &Path, version: &str) -> CoreResult<()> {
        let mut command = self.command(self.environment.uv());
        command
            .args(["venv", "--no-project", "--allow-existing", "--python"])
            .arg(self.environment.python(version))
            .arg(destination);
        self.execution
            .visible(command, "Could not prepare managed Python")
    }

    pub(crate) fn pip(&self, python: &Path, args: &[&str]) -> CoreResult<()> {
        let mut command = self.network_command(self.environment.uv());
        command
            .args(["pip", "install", "--python"])
            .arg(python)
            .args(args);
        self.execution.visible(
            command,
            "Could not install the managed backend dependencies",
        )
    }

    fn install_lato_dino(&self, directory: &Path) -> CoreResult<()> {
        let cache = directory.join("checkpoints");
        fs::create_dir_all(&cache)?;
        self.checkout(
            &directory.join(lato2::DINO_SOURCE),
            "https://github.com/facebookresearch/dinov2.git",
            LATO_DINO_REVISION,
            false,
        )?;
        let destination = cache.join(lato2::DINO_WEIGHT);
        if destination
            .symlink_metadata()
            .is_ok_and(|entry| entry.is_file())
            && weight_matches_sha(&destination, LATO_DINO_SHA256, self.execution)?
        {
            return Ok(());
        }
        let download = cache.join(format!(".download-{}", uuid::Uuid::new_v4()));
        let result = (|| {
            let mut command = self.network_command("curl");
            command
                .args([
                    "--disable",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "2",
                ])
                .arg("--output")
                .arg(&download)
                .arg(LATO_DINO_URL);
            self.execution
                .visible(command, "Could not download the pinned DINOv2 checkpoint")?;
            if !weight_matches_sha(&download, LATO_DINO_SHA256, self.execution)? {
                return Err(CoreError::OperationUnavailable(
                    "LATO.2 DINOv2 checkpoint checksum did not match.".into(),
                ));
            }
            fs::rename(&download, &destination)?;
            Ok(())
        })();
        let _ = fs::remove_file(download);
        result
    }

    fn install_dependencies(&self, id: &str) -> CoreResult<()> {
        let python = self.runtime.join(".venv/bin/python");
        if id.ends_with("-cuda") {
            let torch = if id == TRELLIS_TEXT_CUDA_ID {
                &[
                    "torch==2.4.0",
                    "torchvision==0.19.0",
                    "xformers==0.0.27.post2",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu121",
                ][..]
            } else {
                &[
                    "torch==2.6.0",
                    "torchvision==0.21.0",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu124",
                ][..]
            };
            self.pip(&python, torch)?;
        }
        match id {
            lato2::LATO2_MLX_BACKEND | lato2::LATO2_IMAGE_BACKEND => {
                self.pip(
                    &python,
                    &[
                        "numpy<2",
                        "scipy",
                        "pillow",
                        "trimesh==4.9.0",
                        "tqdm",
                        "einops",
                        "timm",
                        "transformers==4.57.6",
                        "safetensors",
                        "kornia",
                        "huggingface-hub<1",
                    ],
                )?;
                if id == lato2::LATO2_MLX_BACKEND {
                    self.pip(
                        &python,
                        &["mlx==0.31.2", "torch==2.11.0", "torchvision==0.26.0"],
                    )
                } else {
                    self.pip(
                        &python,
                        &[
                            "spconv-cu124==2.3.8",
                            "open3d==0.19.0",
                            "setuptools",
                            "wheel",
                            "ninja",
                        ],
                    )?;
                    self.pip(
                        &python,
                        &[
                            "xformers==0.0.29.post2",
                            "--index-url",
                            "https://download.pytorch.org/whl/cu124",
                        ],
                    )?;
                    self.pip(
                        &python,
                        &[
                            "torch-scatter==2.1.2",
                            "--only-binary=:all:",
                            "--find-links",
                            "https://data.pyg.org/whl/torch-2.6.0+cu124.html",
                        ],
                    )?;
                    let voxels = self.runtime.join("voxel-source/o-voxel");
                    self.pip(
                        &python,
                        &["--no-build-isolation", &voxels.to_string_lossy()],
                    )
                }
            }
            TRELLIS_TEXT_MLX_ID => self.pip(
                &python,
                &[
                    "mlx==0.31.2",
                    "numpy==2.5.5",
                    "pillow==13.0.0",
                    "tokenizers==0.21.4",
                    "trimesh==5.2.1",
                    "fast-simplification==0.1.13",
                ],
            ),
            TRELLIS_TEXT_CUDA_ID => {
                self.pip(
                    &python,
                    &[
                        "numpy<2",
                        "scipy",
                        "pillow",
                        "opencv-python-headless==4.11.0.86",
                        "easydict",
                        "tqdm",
                        "plyfile",
                        "open3d==0.19.0",
                        "rembg[cpu]==2.0.65",
                        "trimesh==4.9.0",
                        "fast-simplification==0.1.13",
                        "transformers==4.48.3",
                        "safetensors",
                        "spconv-cu120==2.3.6",
                        UTILS3D,
                    ],
                )?;
                self.pip(
                    &python,
                    &[
                        "kaolin==0.16.0",
                        "--find-links",
                        "https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html",
                    ],
                )
            }
            "triposg-mlx" => self.pip(
                &python,
                &[
                    "mlx==0.31.1",
                    "numpy",
                    "pillow",
                    "scikit-image",
                    "trimesh",
                    "fast-simplification",
                ],
            ),
            "triposg-cuda" => {
                self.pip(
                    &python,
                    &[
                        "diffusers==0.32.2",
                        "transformers==4.48.3",
                        "einops",
                        "huggingface-hub<1",
                        "safetensors",
                        "opencv-python-headless<4.12",
                        "trimesh",
                        "omegaconf",
                        "scikit-image",
                        "numpy<2",
                        "peft==0.14.0",
                        "jaxtyping",
                        "typeguard",
                        "pillow",
                        "fast-simplification",
                        "setuptools",
                        "wheel",
                        "ninja",
                    ],
                )?;
                self.pip(&python, &["--no-build-isolation", "diso==0.1.4"])
            }
            "trellis2-mlx" | "trellis2-cuda" => {
                self.pip(
                    &python,
                    &[
                        "numpy<2",
                        "opencv-python-headless<4.12",
                        "transformers>=4.40,<5",
                        "huggingface-hub<1",
                        "safetensors",
                        "pillow",
                        "easydict",
                        "plyfile",
                        "zstandard",
                        "kornia",
                        "timm",
                        "trimesh",
                        "xatlas",
                        "fast-simplification",
                        "pygltflib",
                        "tqdm",
                        "imageio",
                        "imageio-ffmpeg",
                        "scipy",
                        "scikit-image",
                        "einops",
                        "setuptools",
                        "wheel",
                        "ninja",
                        UTILS3D,
                    ],
                )?;
                let native = if id == "trellis2-mlx" {
                    self.pip(
                        &python,
                        &["torch==2.11.0", "torchvision==0.26.0", "mlx==0.31.2"],
                    )?;
                    &[
                        "git+https://github.com/pedronaugusto/mtldiffrast.git@db3186be168a495f43ea095f7311a18a4de0a74c",
                        "git+https://github.com/pedronaugusto/mtlmesh.git@4a46faae8ab6def6f308c499e22a23020cdacd5b",
                        "git+https://github.com/pedronaugusto/mtlgemm.git@c2e5d3fa15152bc4aef65773cab1ded5a1855d38",
                    ]
                } else {
                    &[
                        "git+https://github.com/JeffreyXiang/CuMesh.git@12289e1062f0603f2f0d0771b02e1395d247f26f",
                        "git+https://github.com/JeffreyXiang/FlexGEMM.git@6dd94a859c26ee8246888502eada3dd8ad85532e",
                        "git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae",
                    ]
                };
                for package in native {
                    self.pip(&python, &["--no-build-isolation", package])?;
                }
                let local = self.runtime.join("source/o-voxel");
                self.pip(&python, &["--no-build-isolation", &local.to_string_lossy()])
            }
            _ => unreachable!("only catalog profiles have installers"),
        }
    }

    fn verify(&self, id: &str) -> CoreResult<()> {
        let imports = match id {
            lato2::LATO2_MLX_BACKEND => {
                "import mlx.core as mx, torch, torchvision, transformers, trimesh; assert mx.metal.is_available(); mx.eval(mx.ones((1, 1)) @ mx.ones((1, 1)))"
            }
            lato2::LATO2_IMAGE_BACKEND => {
                "import torch, open3d, spconv.pytorch, xformers.ops, torch_scatter, transformers; import importlib.util, types; spec=importlib.util.find_spec('o_voxel'); module=types.ModuleType('o_voxel'); module.__path__=spec.submodule_search_locations; sys.modules['o_voxel']=module; from o_voxel.convert import mesh_to_flexible_dual_grid; import models; assert torch.cuda.is_available(); torch.ones(1, device='cuda').sum().item()"
            }
            TRELLIS_TEXT_MLX_ID => {
                "import mlx.core as mx, tokenizers, trimesh; assert mx.metal.is_available()"
            }
            TRELLIS_TEXT_CUDA_ID => {
                "import torch, kaolin, spconv.pytorch, xformers.ops, trellis; assert torch.cuda.is_available()"
            }
            "trellis2-mlx" => {
                "import mlx.core as mx, torch, mtldiffrast, o_voxel, cumesh, flex_gemm; from mlx_backend.pipeline import create_mlx_pipeline; assert mx.metal.is_available() and torch.backends.mps.is_available()"
            }
            "trellis2-cuda" => {
                "import torch, o_voxel, cumesh, flex_gemm, nvdiffrast.torch; from trellis2.pipelines import Trellis2ImageTo3DPipeline; assert torch.cuda.is_available()"
            }
            "triposg-mlx" => {
                "import mlx.core as mx; from triposg import pipeline; assert mx.metal.is_available()"
            }
            "triposg-cuda" => {
                "import torch, diso; from triposg.pipelines.pipeline_triposg import TripoSGPipeline; assert torch.cuda.is_available()"
            }
            _ => unreachable!("only catalog profiles have installers"),
        };
        let mut source = self.runtime.join("source");
        if id == "triposg-mlx" {
            source = source.join(TRIPOSG_PORT);
        }
        let mut command = self.command(self.runtime.join(".venv/bin/python"));
        command
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env(
                "ATTN_BACKEND",
                if matches!(id, TRELLIS_TEXT_CUDA_ID | lato2::LATO2_IMAGE_BACKEND) {
                    "xformers"
                } else {
                    "sdpa"
                },
            )
            .env("SPARSE_BACKEND", "spconv")
            .env("SPCONV_ALGO", "native")
            .args([
                "-I",
                "-B",
                "-c",
                &format!("import sys; sys.path.insert(0, sys.argv[1]); {imports}"),
            ])
            .arg(source);
        self.execution
            .visible(command, "Managed backend import or GPU preflight failed")
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::external_generation::PROFILES;

    #[test]
    fn pinned_downloads_cover_every_generation_file() {
        for profile in PROFILES {
            let mut downloaded = BTreeSet::new();
            for snapshot in snapshots(profile.id) {
                assert_eq!(snapshot.revision.len(), 40);
                assert!(
                    snapshot
                        .revision
                        .bytes()
                        .all(|byte| byte.is_ascii_hexdigit())
                );
                assert!(!snapshot.files.is_empty());
                assert_eq!(snapshot.repo == DINO_REPO, snapshot.directory == "dinov3");
                for file in snapshot.files {
                    assert!(downloaded.insert(format!("{}/{file}", snapshot.directory)));
                }
            }
            let expected = if profile.id == "triposg-mlx" {
                TRIPOSG_CUDA_FILES
                    .iter()
                    .map(|file| format!("original/{file}"))
                    .collect()
            } else {
                profile
                    .required_model_files()
                    .into_iter()
                    .filter(|file| !(lato2::is_backend(profile.id) && file.starts_with("dinov2/")))
                    .collect()
            };
            assert_eq!(downloaded, expected, "{}", profile.id);
        }
    }

    #[test]
    fn model_removal_keeps_environment_and_existing_operator_install() {
        let root =
            std::env::temp_dir().join(format!("meshharbor-install-{}", uuid::Uuid::new_v4()));
        let profile = ExternalProfile::find(TRELLIS_TEXT_MLX_ID).unwrap();
        let legacy = root.join("runtimes/trellis-text-mlx/weights");
        let managed = profile.managed_root(&root);
        fs::create_dir_all(&legacy).unwrap();
        fs::create_dir_all(managed.join("weights")).unwrap();
        fs::create_dir(managed.join(".venv")).unwrap();
        fs::create_dir_all(managed.join("home/.cache/huggingface/xet")).unwrap();
        assert!(profile.remove_models(&root).is_err());
        assert!(managed.join("weights").exists());
        fs::write(managed.join(OWNER_FILE), profile.id).unwrap();
        assert!(profile.removable_model_files(&root).unwrap());
        profile.remove_models(&root).unwrap();
        assert!(!managed.join("weights").exists());
        assert!(!managed.join("home/.cache/huggingface/xet").exists());
        assert!(managed.join(".venv").exists());
        assert!(legacy.exists());
        assert!(!profile.removable_model_files(&root).unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn downloads_use_the_configured_proxy_but_preflight_and_workers_do_not() {
        use crate::command_env::tests::{assert_offline, assert_online, behind_a_proxy};
        if !behind_a_proxy(
            "external_installer::tests::downloads_use_the_configured_proxy_but_preflight_and_workers_do_not",
        ) {
            return;
        }
        let environment = ModelEnvironment::fixture(Path::new("/environment"));
        let installer =
            Installer::new(Path::new("/runtime"), &environment, JobExecution::default());
        assert_online(&installer.network_command("uv"));
        assert_offline(&installer.command("python"));
    }

    #[cfg(unix)]
    fn write_script(path: &Path, contents: &str) {
        use std::os::unix::fs::PermissionsExt;
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// Behaves like Git around its lock: a fetch that is killed leaves
    /// `shallow.lock` behind, and the next fetch in that repository fails.
    #[cfg(unix)]
    const FAKE_GIT: &str = r#"#!/bin/sh
echo "$*" >> "$HOME/git.log"
if [ "$1" = init ]; then mkdir -p "$2/.git"; exit; fi
cd "$2" || exit 1
case "$*" in
    *" fetch "*)
        [ ! -e .git/shallow.lock ] || exit 128
        : > .git/shallow.lock
        if [ -e "$HOME/interrupt-fetch" ]; then exit 137; fi
        rm .git/shallow.lock
        ;;
    *" checkout "*) for revision; do :; done; echo "$revision" > source.txt ;;
esac
"#;

    #[cfg(unix)]
    #[test]
    fn an_interrupted_checkout_does_not_block_the_next_one() {
        let root = std::env::temp_dir().join(format!("meshharbor-git-{}", uuid::Uuid::new_v4()));
        let home = root.join("home");
        fs::create_dir_all(&home).unwrap();
        write_script(&root.join(".venv/bin/git"), FAKE_GIT);
        let environment = ModelEnvironment::fixture(&root);
        let installer = Installer::new(&root, &environment, JobExecution::default());
        let source = root.join("source");
        let checkout = |revision| installer.checkout(&source, "https://repo", revision, true);
        let commands = || {
            fs::read_to_string(home.join("git.log"))
                .unwrap()
                .lines()
                .count()
        };

        // A checkout from an older version that was killed in the middle.
        fs::create_dir_all(source.join(".git")).unwrap();
        fs::write(source.join(".git/shallow.lock"), "").unwrap();
        // An attempt whose process was killed before it could clean up.
        fs::create_dir_all(root.join(".source-checkout-abandoned/new/.git")).unwrap();
        fs::write(home.join("interrupt-fetch"), "").unwrap();
        assert!(checkout("first").is_err());
        assert!(source.join(".git/shallow.lock").exists());
        fs::remove_file(home.join("interrupt-fetch")).unwrap();
        checkout("first").unwrap();
        assert_eq!(
            fs::read_to_string(source.join("source.txt")).unwrap(),
            "first\n"
        );
        assert!(!source.join(".git/shallow.lock").exists());

        // A finished checkout is reused without running Git; a new pin is not.
        let before = commands();
        checkout("first").unwrap();
        assert_eq!(commands(), before);
        checkout("second").unwrap();
        assert_eq!(
            fs::read_to_string(source.join("source.txt")).unwrap(),
            "second\n"
        );
        assert!(fs::read_dir(&root).unwrap().all(|entry| {
            let name = entry.unwrap().file_name();
            !name.to_string_lossy().contains("-checkout-")
        }));
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn an_interrupted_reinstall_is_not_ready_until_it_finishes() {
        let root = std::env::temp_dir().join(format!("meshharbor-env-{}", uuid::Uuid::new_v4()));
        let profile = ExternalProfile::find("triposg-mlx").unwrap();
        let runtime = profile.managed_root(&root);
        let write = |path: PathBuf, contents: &str| {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents).unwrap();
        };
        fs::create_dir_all(runtime.join("home")).unwrap();
        fs::write(runtime.join(OWNER_FILE), profile.id).unwrap();
        write_script(
            &runtime.join(".venv/bin/git"),
            r#"#!/bin/sh
if [ "$1" = init ]; then mkdir -p "$2/.git"; exit; fi
port="$2/src/mlx_agent/resources/ports/mlx-3d/triposg"
mkdir -p "$port" && echo pinned > "$port/pipeline.py"
"#,
        );
        write_script(
            &runtime.join(".venv/bin/python"),
            "#!/bin/sh\n[ ! -e \"$HOME/fail-verify\" ]\n",
        );
        write_script(
            &root.join("tools/uv"),
            "#!/bin/sh\n[ \"$1\" = venv ] || [ ! -e \"$HOME/fail-install\" ]\n",
        );
        let environment = ModelEnvironment::fixture(&root.join("tools"));
        let installer = Installer::new(&runtime, &environment, JobExecution::default());
        let prepare = || profile.prepare_environment(&root, &installer, "3.12");
        let ready = || profile.active_root(&root) == runtime && profile.local_files_ready(&root);

        // An installation from a version that kept no environment record.
        prepare().unwrap();
        fs::remove_file(runtime.join(".meshharbor-environment.json")).unwrap();
        for file in profile.required_model_files() {
            write(runtime.join("weights").join(file), "weights");
        }
        write(
            runtime.join("activate.json"),
            &json!({"source_revision": profile.revision, "authorized_local_use": true}).to_string(),
        );
        assert!(ready(), "an existing installation keeps working");

        for failure in ["fail-install", "fail-verify"] {
            write(runtime.join("home").join(failure), "");
            assert!(prepare().is_err());
            assert!(!ready(), "{failure} left a backend that reports ready");
            fs::remove_file(runtime.join("home").join(failure)).unwrap();
            prepare().unwrap();
            assert!(ready());
        }

        // Failing before the packages change leaves the installation usable.
        fs::remove_dir_all(runtime.join("source/.git")).unwrap();
        write_script(&runtime.join(".venv/bin/git"), "#!/bin/sh\nexit 128\n");
        assert!(prepare().is_err());
        assert!(ready());
        fs::remove_dir_all(root).unwrap();
    }
}
