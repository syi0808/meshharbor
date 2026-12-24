//! Installs and starts the Python environment of a backend.
//!
//! Everything a backend runs comes from this binary: its source is written to
//! `source/<version>`, the packages it needs are pinned in that source, and the
//! environment records what it was built from. After an update, an environment
//! that was built from other inputs counts as not installed.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};

use super::{Accelerator, Backend, Bundle, Family};
use crate::{
    CoreError, CoreResult,
    command_env::{inherited, isolated_command, network_variables, path_with},
    install_marker::{EnvironmentState, InstallMarker},
    job_execution::JobExecution,
    model_environment::{ModelEnvironment, PYTHON},
    model_storage::{
        StagedDirectory, managed_directory, remove_managed_directories, write_atomically,
    },
};

const OWNER_FILE: &str = ".meshharbor-managed";
/// What earlier versions kept beside the environment: checkouts of the upstream
/// repositories, generated workers, and a package cache for each backend.
const FORMER_DIRECTORIES: [&str; 7] = [
    "entrypoint",
    "naf-converter",
    "sam2-mlx",
    "uv-cache",
    "voxel-source",
    "worker",
    "hf-browser-cli-1.20.1",
];

pub(crate) struct ManagedRuntime {
    pub backend: &'static Backend,
    pub(super) data_root: PathBuf,
    root: PathBuf,
}

/// Paths that replace the managed ones, for tests and for people who keep the
/// large Pixal3D files elsewhere.
fn override_path(backend: &Backend, name: &str) -> Option<PathBuf> {
    if backend.family != Family::Pixal3d {
        return None;
    }
    let accelerator = if backend.id.ends_with("-mlx") {
        "MLX"
    } else {
        "CUDA"
    };
    let path = env::var_os(format!("MESHHARBOR_PIXAL3D_{accelerator}_{name}"))?;
    std::path::absolute(path).ok()
}

impl ManagedRuntime {
    pub(crate) fn new(data_root: &Path, backend: &'static Backend) -> Self {
        let data_root = std::path::absolute(data_root).unwrap_or_else(|_| data_root.to_path_buf());
        let root =
            override_path(backend, "HOME").unwrap_or_else(|| data_root.join(backend.directory()));
        Self {
            backend,
            data_root,
            root,
        }
    }

    fn ready_in(data_root: &Path, family: Family) -> Option<Self> {
        Backend::in_family(family)
            .map(|backend| Self::new(data_root, backend))
            .find(Self::is_ready)
    }

    pub(crate) fn any_ready(data_root: &Path, family: Family) -> bool {
        Self::ready_in(data_root, family).is_some()
    }

    /// The named backend of a model, or with `auto` one that is ready.
    pub(crate) fn select(data_root: &Path, family: Family, backend_id: &str) -> CoreResult<Self> {
        if backend_id == "auto" {
            return Self::ready_in(data_root, family).ok_or_else(|| {
                CoreError::OperationUnavailable(format!(
                    "{} is not installed. Install it in Studio → Settings → Models.",
                    family.title()
                ))
            });
        }
        let backend = Backend::in_family(family)
            .find(|backend| backend.id == backend_id)
            .ok_or_else(|| {
                let ids = Backend::in_family(family)
                    .map(|backend| backend.id)
                    .collect::<Vec<_>>();
                CoreError::InvalidInput(format!("backend_id must be auto, {}.", ids.join(", or ")))
            })?;
        let runtime = Self::new(data_root, backend);
        runtime.require_ready()?;
        Ok(runtime)
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    /// Whether it is kept in MeshHarbor's data directory, where MeshHarbor may
    /// remove files again.
    pub(super) fn is_managed(&self) -> bool {
        override_path(self.backend, "HOME").is_none()
    }

    pub(crate) fn python(&self) -> PathBuf {
        override_path(self.backend, "PYTHON").unwrap_or_else(|| {
            self.root.join(if cfg!(windows) {
                ".venv/Scripts/python.exe"
            } else {
                ".venv/bin/python"
            })
        })
    }

    fn bundle(&self) -> &'static Bundle {
        self.backend.bundle()
    }

    /// The source of this version. Versions are kept apart, so that writing the
    /// new one cannot disturb a worker that still runs from the old one.
    pub(crate) fn source(&self) -> PathBuf {
        self.root.join("source").join(self.bundle().version)
    }

    fn requirements(&self) -> &'static str {
        let name = format!("requirements/{}.txt", self.backend.id);
        self.file(&name).expect("every backend has pinned packages")
    }

    fn file(&self, name: &str) -> Option<&'static str> {
        self.bundle()
            .files
            .iter()
            .find(|(path, _)| *path == name)
            .map(|(_, contents)| *contents)
    }

    /// Packages with compiled code that are part of the source, in the order in
    /// which they are installed.
    fn native_packages(&self) -> impl Iterator<Item = &'static str> {
        self.file(&format!("requirements/{}.native", self.backend.id))
            .unwrap_or_default()
            .lines()
            .map(|line| line.split('#').next().unwrap_or_default().trim())
            .filter(|line| !line.is_empty())
    }

    fn native_files(&self) -> impl Iterator<Item = &'static (&'static str, &'static str)> {
        self.bundle().files.iter().filter(|(path, _)| {
            self.native_packages()
                .any(|package| Path::new(path).starts_with(package))
        })
    }

    pub(crate) fn marker(&self) -> InstallMarker {
        let mut inputs = vec![PYTHON.as_bytes(), self.requirements().as_bytes()];
        for (path, contents) in self.native_files() {
            inputs.push(path.as_bytes());
            inputs.push(contents.as_bytes());
        }
        InstallMarker::new(&self.root, &inputs)
    }

    /// Whether MeshHarbor created the directory. Fails if something else did.
    pub(super) fn is_owned(&self) -> CoreResult<bool> {
        if !self.is_managed() {
            return Ok(true);
        }
        let exists = managed_directory(&self.data_root, &self.backend.directory());
        let Some((directory, mark)) = self.backend.owner() else {
            return exists;
        };
        if !managed_directory(&self.data_root, &directory)? {
            return Ok(false);
        }
        let file = self.data_root.join(&directory).join(OWNER_FILE);
        if !file
            .symlink_metadata()
            .is_ok_and(|entry| entry.is_file() && entry.len() == mark.len() as u64)
            || fs::read(&file)? != mark.as_bytes()
        {
            return Err(CoreError::OperationUnavailable(format!(
                "{} is not owned by MeshHarbor. Move it aside before installing.",
                self.data_root.join(directory).display()
            )));
        }
        exists
    }

    /// Mark the directory that the backends of a family share as MeshHarbor's,
    /// for files that do not belong to one of them.
    pub(crate) fn claim_family(data_root: &Path, family: Family) -> CoreResult<()> {
        Self::new(data_root, Backend::of(family, Accelerator::Mlx)).claim_owner()
    }

    fn claim_owner(&self) -> CoreResult<()> {
        if !self.is_owned()?
            && let Some((directory, mark)) = self.backend.owner()
        {
            let directory = self.data_root.join(directory);
            let file = directory.join(OWNER_FILE);
            if !file.is_file() {
                fs::create_dir_all(directory.parent().expect("inside the data directory"))?;
                fs::create_dir(&directory)?;
                fs::write(file, mark)?;
            }
        }
        Ok(())
    }

    pub(super) fn claim(&self) -> CoreResult<()> {
        self.claim_owner()?;
        fs::create_dir_all(&self.root)?;
        if self.is_managed() {
            // None of these may be a link to somewhere else.
            for name in [
                ".venv",
                "source",
                "home",
                "home/.cache/huggingface",
                "weights",
            ] {
                self.managed_directory(name)?;
            }
        }
        fs::create_dir_all(self.home())?;
        Ok(())
    }

    pub(super) fn managed_directory(&self, relative: &str) -> CoreResult<bool> {
        managed_directory(
            &self.data_root,
            &format!("{}/{relative}", self.backend.directory()),
        )
    }

    pub(super) fn remove_directories(&self, names: &[&str]) -> CoreResult<()> {
        if !self.is_managed() {
            return Ok(());
        }
        let paths = names
            .iter()
            .map(|name| format!("{}/{name}", self.backend.directory()))
            .collect::<Vec<_>>();
        remove_managed_directories(
            &self.data_root,
            &paths.iter().map(String::as_str).collect::<Vec<_>>(),
        )
    }

    /// Why the environment cannot be used, or `None` if it can.
    pub(crate) fn environment_problem(&self) -> Option<String> {
        let id = self.backend.id;
        if override_path(self.backend, "PYTHON").is_some() {
            return (!self.python().is_file())
                .then(|| format!("There is no Python at {}.", self.python().display()));
        }
        match self.is_owned() {
            Ok(true) => {}
            Ok(false) => return Some(format!("{id} is not installed.")),
            Err(error) => return Some(error.to_string()),
        }
        match self.marker().state() {
            EnvironmentState::Current if self.python().is_file() => None,
            EnvironmentState::Current | EnvironmentState::Incomplete => Some(format!(
                "The last installation of {id} did not finish. Install it again; downloaded model files are kept."
            )),
            EnvironmentState::Stale => Some(needs_update(id)),
            EnvironmentState::Unrecorded if self.python().is_file() => Some(needs_update(id)),
            EnvironmentState::Unrecorded => Some(format!("{id} is not installed.")),
        }
    }

    pub(crate) fn missing(&self) -> Vec<String> {
        self.environment_problem()
            .into_iter()
            .chain(
                self.missing_model_files()
                    .into_iter()
                    .map(|file| format!("Missing model file: {}", file.display())),
            )
            .collect()
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.backend.accelerator.target_supported()
            && self.environment_problem().is_none()
            && self.missing_model_files().is_empty()
    }

    pub(crate) fn require_ready(&self) -> CoreResult<()> {
        let id = self.backend.id;
        if !self.backend.accelerator.target_supported() {
            return self.backend.accelerator.require_host();
        }
        let missing = self.missing();
        if missing.is_empty() {
            return Ok(());
        }
        Err(CoreError::OperationUnavailable(format!(
            "{id} is not ready. Install it in Studio → Settings → Models. {}",
            missing.join(" ")
        )))
    }

    /// A command that sees none of the caller's settings or credentials.
    pub(crate) fn command(&self, program: impl AsRef<std::ffi::OsStr>) -> Command {
        let home = self.home();
        let mut command = isolated_command(program);
        command
            .current_dir(&self.root)
            .stdin(Stdio::null())
            .env(
                "PATH",
                path_with(self.python().parent().map(Path::to_path_buf)),
            )
            .env("HF_HOME", home.join(".cache/huggingface"))
            .env("HOME", home)
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("HF_HUB_DISABLE_UPDATE_CHECK", "1")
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
    pub(super) fn network_command(&self, program: impl AsRef<std::ffi::OsStr>) -> Command {
        let mut command = self.command(program);
        command.envs(network_variables());
        command
    }

    /// A script of this backend. It must not download anything.
    fn script(&self, name: &str) -> Command {
        let mut command = self.command(self.python());
        command
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            // Only the script's own directory and the environment are searched
            // for modules. `-I` would leave out the first.
            .args(["-E", "-s", "-B", "-u"])
            .arg(self.source().join(name));
        command
    }

    /// The worker of this backend, which runs in the directory of its job.
    pub(crate) fn worker(&self, directory: &Path) -> CoreResult<Command> {
        // An update can change the source without changing the packages.
        self.write_source()?;
        let mut command = self.script("worker.py");
        command.current_dir(directory);
        Ok(command)
    }

    pub(super) fn write_source(&self) -> CoreResult<()> {
        let native = |path: &str| path.starts_with("native/");
        write_files(
            &self.source(),
            self.bundle().files.iter().filter(|(path, _)| !native(path)),
        )
    }

    /// Install the environment and every model file it needs.
    pub(crate) fn install(&self, execution: JobExecution<'_>) -> CoreResult<()> {
        self.backend.accelerator.require_host()?;
        execution.stage("prepare_runtime")?;
        let tools = ModelEnvironment::require(&self.data_root)?;
        self.claim()?;
        if self.backend.family.needs_dinov3() {
            execution.stage("check_model_access")?;
            self.backend.accelerator.require_dinov3(&self.data_root)?;
        }
        self.install_environment(&tools, execution)?;
        self.install_model_files(&tools, execution)
    }

    pub(super) fn install_environment(
        &self,
        tools: &ModelEnvironment,
        execution: JobExecution<'_>,
    ) -> CoreResult<()> {
        execution.stage("prepare_source")?;
        self.write_source()?;
        if self.environment_problem().is_none() {
            execution.stage("verify_environment")?;
            match self.check(execution) {
                Ok(()) => return self.remove_former_files(),
                Err(CoreError::Cancelled) => return Err(CoreError::Cancelled),
                Err(_) => {
                    execution.note("The installed packages do not work. Installing them again.")?
                }
            }
        }
        self.marker().install(
            execution,
            || {
                execution.stage("install_dependencies")?;
                self.install_packages(tools, execution)
            },
            |()| {
                execution.stage("verify_environment")?;
                self.check(execution)
            },
        )?;
        self.remove_former_files()
    }

    fn install_packages(
        &self,
        tools: &ModelEnvironment,
        execution: JobExecution<'_>,
    ) -> CoreResult<()> {
        // Start again instead of changing an environment that may have been
        // made with another Python.
        self.remove_directories(&[".venv"])?;
        let uv = |network: bool| {
            let mut command = if network {
                self.network_command(tools.uv())
            } else {
                self.command(tools.uv())
            };
            command
                .env("UV_NO_CONFIG", "1")
                .env("UV_PYTHON_DOWNLOADS", "never")
                // Backends share most of their large packages.
                .env("UV_CACHE_DIR", tools.uv_cache())
                // PyTorch's index also has old versions of common packages. Look
                // for each pinned version in both indexes.
                .env("UV_INDEX_STRATEGY", "unsafe-best-match");
            command
        };
        let mut venv = uv(false);
        venv.args(["venv", "--no-project", "--allow-existing", "--python"])
            .arg(tools.python())
            .arg(self.root.join(".venv"));
        execution.visible(venv, "Could not prepare the Python environment")?;

        let python = self.root.join(".venv").join(if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        });
        let mut pip = uv(true);
        pip.args(["pip", "install", "--python"])
            .arg(&python)
            .arg("-r")
            .arg(
                self.source()
                    .join(format!("requirements/{}.txt", self.backend.id)),
            );
        execution.visible(pip, "Could not install the packages of this backend")?;

        if self.native_packages().next().is_none() {
            return Ok(());
        }
        // Builds write into their source, so they get a copy of it.
        let build = StagedDirectory::create(&self.root, ".build-")?;
        write_files(&build.0, self.native_files())?;
        for package in self.native_packages() {
            let mut pip = uv(true);
            pip.args([
                "pip",
                "install",
                "--no-build-isolation",
                "--no-deps",
                "--python",
            ])
            .arg(&python)
            .arg(build.0.join(package));
            execution.visible(pip, "Could not build a compiled package of this backend")?;
        }
        Ok(())
    }

    /// Import everything the worker needs and use the accelerator once.
    fn check(&self, execution: JobExecution<'_>) -> CoreResult<()> {
        let mut command = self.script("check.py");
        command.arg(self.backend.id);
        execution
            .with_timeout(Duration::from_secs(600))
            .visible(command, "The installed backend did not pass its check")
    }

    fn remove_former_files(&self) -> CoreResult<()> {
        if !self.is_managed() {
            return Ok(());
        }
        let mut names = FORMER_DIRECTORIES
            .map(str::to_owned)
            .into_iter()
            .collect::<Vec<_>>();
        for entry in fs::read_dir(self.root.join("source"))? {
            let entry = entry?;
            let name = entry.file_name();
            if name == self.bundle().version {
                continue;
            }
            match name.to_str() {
                Some(name) if entry.file_type()?.is_dir() => names.push(format!("source/{name}")),
                _ => fs::remove_file(entry.path())?,
            }
        }
        self.remove_directories(&names.iter().map(String::as_str).collect::<Vec<_>>())
    }
}

fn needs_update(id: &str) -> String {
    format!(
        "This version of MeshHarbor needs other packages for {id}. Install it again; downloaded model files are kept."
    )
}

/// Write the files that are missing or different. Workers may be reading the
/// others, so each one is replaced whole.
fn write_files(
    directory: &Path,
    files: impl Iterator<Item = &'static (&'static str, &'static str)>,
) -> CoreResult<()> {
    for (relative, contents) in files {
        let target = directory.join(relative);
        if fs::read(&target).is_ok_and(|current| current == contents.as_bytes()) {
            continue;
        }
        fs::create_dir_all(target.parent().expect("a file below the directory"))?;
        write_atomically(&target, contents.as_bytes())?;
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::{
        backend::{
            BACKENDS,
            testing::{install_fake, put_file, put_script},
        },
        model_environment::ModelEnvironment,
    };

    /// Installs like uv: `venv` makes a Python, `pip` can be made to fail.
    const FAKE_UV: &str = r#"echo "$* token=$HF_TOKEN" >> "$HOME/uv.log"
if [ "$1" = venv ]; then
    for environment; do :; done
    mkdir -p "$environment/bin"
    printf '#!/bin/sh\necho "$@" >> "$HOME/python.log"\n[ ! -e "$HOME/fail-check" ]\n' > "$environment/bin/python"
    chmod +x "$environment/bin/python"
    exit
fi
[ ! -e "$HOME/fail-install" ]
"#;

    fn installation(id: &str) -> (StagedDirectory, ManagedRuntime, ModelEnvironment) {
        let root = StagedDirectory::create(&env::temp_dir(), "meshharbor-environment-").unwrap();
        put_script(&root.0.join("tools/uv"), FAKE_UV);
        let tools = ModelEnvironment::fixture(&root.0.join("tools"));
        let runtime = ManagedRuntime::new(&root.0, Backend::find(id).unwrap());
        runtime.claim().unwrap();
        (root, runtime, tools)
    }

    /// `MESHHARBOR_TEST_DATA_DIR` keeps the installations, and
    /// `MESHHARBOR_TEST_BACKEND` limits the test to one of them.
    #[test]
    #[ignore = "downloads the packages of every backend for this computer"]
    fn the_packages_of_each_backend_install_and_pass_the_check() {
        let temporary = StagedDirectory::create(&env::temp_dir(), "meshharbor-packages-").unwrap();
        let root = env::var_os("MESHHARBOR_TEST_DATA_DIR")
            .map_or_else(|| temporary.0.clone(), PathBuf::from);
        let only = env::var("MESHHARBOR_TEST_BACKEND").ok();
        ModelEnvironment::prepare(&root, JobExecution::default()).unwrap();
        let tools = ModelEnvironment::require(&root).unwrap();
        for backend in BACKENDS.iter().filter(|backend| {
            backend.accelerator.host_supported()
                && only.as_deref().is_none_or(|id| id == backend.id)
        }) {
            println!("{}", backend.id);
            let runtime = ManagedRuntime::new(&root, backend);
            runtime.claim().unwrap();
            runtime
                .install_environment(&tools, JobExecution::default())
                .unwrap();
            assert_eq!(runtime.environment_problem(), None, "{}", backend.id);
        }
    }

    fn log(runtime: &ManagedRuntime, name: &str) -> String {
        fs::read_to_string(runtime.home().join(name)).unwrap_or_default()
    }

    #[test]
    fn an_interrupted_installation_is_not_ready_until_it_finishes() {
        let (_root, runtime, tools) = installation("geosam2-mlx");
        let install = || runtime.install_environment(&tools, JobExecution::default());
        assert!(runtime.environment_problem().is_some());
        install().unwrap();
        assert_eq!(runtime.environment_problem(), None);

        // What is installed and still works is not installed again.
        let before = log(&runtime, "uv.log");
        install().unwrap();
        assert_eq!(log(&runtime, "uv.log"), before);

        for failure in ["fail-install", "fail-check"] {
            let failure = runtime.home().join(failure);
            // An environment that stopped working is replaced, not kept.
            fs::remove_file(runtime.python()).unwrap();
            put_file(&failure);
            assert!(install().is_err());
            assert!(runtime.environment_problem().is_some());
            fs::remove_file(&failure).unwrap();
            install().unwrap();
            assert_eq!(runtime.environment_problem(), None);
        }
    }

    #[test]
    fn packages_come_from_the_pinned_file_and_the_shared_cache() {
        let (_root, runtime, tools) = installation("trellis2-mlx");
        runtime
            .install_environment(&tools, JobExecution::default())
            .unwrap();
        let log = log(&runtime, "uv.log");
        let pinned = runtime.source().join("requirements/trellis2-mlx.txt");
        assert!(pinned.is_file());
        assert!(log.contains(&format!("-r {}", pinned.display())), "{log}");
        assert!(log.lines().all(|line| line.ends_with("token=")), "{log}");
        assert!(tools.uv_cache().starts_with(&runtime.data_root) || !runtime.is_managed());
        // Compiled packages are built from a copy, which is removed again.
        let built = log
            .lines()
            .filter(|line| line.contains("--no-build-isolation --no-deps"))
            .count();
        assert_eq!(built, runtime.native_packages().count());
        assert!(fs::read_dir(runtime.root()).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".build-")
        }));
    }

    #[test]
    fn a_worker_runs_the_source_of_this_version() {
        let root = StagedDirectory::create(&env::temp_dir(), "meshharbor-source-").unwrap();
        let runtime = install_fake(&root.0, Backend::find("geosam2-mlx").unwrap(), "exit 0");
        let worker = runtime.source().join("worker.py");
        let bundled = fs::read_to_string(&worker).unwrap();
        fs::write(&worker, "changed").unwrap();
        fs::remove_file(runtime.source().join("check.py")).unwrap();
        let command = runtime.worker(&root.0).unwrap();
        assert_eq!(fs::read_to_string(&worker).unwrap(), bundled);
        assert!(runtime.source().join("check.py").is_file());
        assert!(command.get_args().any(|argument| argument == worker));
        assert_eq!(command.get_current_dir(), Some(root.0.as_path()));
    }

    #[test]
    fn another_set_of_packages_needs_an_update() {
        let root = StagedDirectory::create(&env::temp_dir(), "meshharbor-stale-").unwrap();
        let backend = Backend::find("trellis-text-mlx").unwrap();
        let runtime = install_fake(&root.0, backend, "exit 0");
        assert!(runtime.environment_problem().is_none());
        InstallMarker::new(runtime.root(), &[b"older packages"])
            .install(JobExecution::default(), || Ok(()), |()| Ok(()))
            .unwrap();
        let problem = runtime.environment_problem().unwrap();
        assert!(problem.contains("needs other packages"), "{problem}");
        let error = runtime.require_ready();
        assert!(error.is_err());
    }

    #[test]
    fn only_what_earlier_versions_left_is_removed() {
        let (_root, runtime, tools) = installation("geosam2-mlx");
        for old in [
            "sam2-mlx/setup.py",
            "uv-cache/wheel",
            "source/old/worker.py",
        ] {
            put_file(&runtime.root().join(old));
        }
        for kept in ["home/.cache/huggingface/token", "weights/model.ckpt"] {
            put_file(&runtime.root().join(kept));
        }
        runtime
            .install_environment(&tools, JobExecution::default())
            .unwrap();
        for old in ["sam2-mlx", "uv-cache", "source/old"] {
            assert!(!runtime.root().join(old).exists(), "{old}");
        }
        for kept in ["home/.cache/huggingface/token", "weights/model.ckpt"] {
            assert!(runtime.root().join(kept).is_file(), "{kept}");
        }
    }

    #[test]
    fn a_directory_that_something_else_made_is_not_used() {
        let root = StagedDirectory::create(&env::temp_dir(), "meshharbor-unowned-").unwrap();
        let runtime = ManagedRuntime::new(&root.0, Backend::find("geosam2-cuda").unwrap());
        let file = runtime.weights().join("someone-elses.ckpt");
        put_file(&file);
        assert!(runtime.claim().is_err());
        assert!(runtime.environment_problem().unwrap().contains("not owned"));
        assert!(runtime.remove_model_files().is_err());
        assert!(file.is_file());

        // Neither is a link out of the data directory.
        let other = ManagedRuntime::new(&root.0, Backend::find("pixal3d-mlx").unwrap());
        fs::create_dir_all(other.root()).unwrap();
        std::os::unix::fs::symlink(root.0.join("runtimes"), other.root().join("weights")).unwrap();
        assert!(other.claim().is_err());
    }

    #[test]
    fn only_a_backend_of_the_model_can_be_selected() {
        let root = StagedDirectory::create(&env::temp_dir(), "meshharbor-select-").unwrap();
        let select = |id: &str| ManagedRuntime::select(&root.0, Family::GeoSam2, id);
        assert!(matches!(
            select("pixal3d-mlx"),
            Err(CoreError::InvalidInput(_))
        ));
        assert!(matches!(
            select("auto"),
            Err(CoreError::OperationUnavailable(_))
        ));
        assert!(!ManagedRuntime::any_ready(&root.0, Family::GeoSam2));
        let backend = Backend::of(Family::GeoSam2, Accelerator::default_for_host());
        install_fake(&root.0, backend, "exit 0");
        if backend.accelerator.target_supported() {
            for id in ["auto", backend.id] {
                assert_eq!(select(id).unwrap().backend.id, backend.id);
            }
        }
    }

    #[test]
    fn downloads_use_the_configured_proxy_but_workers_and_checks_do_not() {
        use crate::command_env::tests::{assert_offline, assert_online, behind_a_proxy, variable};
        if !behind_a_proxy(
            "backend::environment::tests::downloads_use_the_configured_proxy_but_workers_and_checks_do_not",
        ) {
            return;
        }
        for backend in crate::backend::BACKENDS {
            let runtime = ManagedRuntime::new(Path::new("/data"), backend);
            assert_online(&runtime.network_command("uv"));
            assert_offline(&runtime.command("git"));
            let worker = runtime.script("worker.py");
            assert_offline(&worker);
            assert_eq!(variable(&worker, "HF_HUB_OFFLINE").unwrap(), "1");
            assert_eq!(variable(&worker, "HOME").unwrap(), runtime.home());
        }
    }
}
