use std::{
    env, fs, io,
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    CoreError, CoreResult,
    command_env::{inherited, isolated_command, network_variables},
    huggingface_browser::PACKAGE,
    install_marker::{EnvironmentState, InstallMarker},
    job_execution::{JobExecution, Probe},
    model_storage::{
        managed_directory, managed_file_size, remove_managed_directories, symlink_file,
    },
    uv_bootstrap::{
        download_uv_tracked, is_executable, local_tool_dirs, managed_executable, uv_candidates,
        uv_executable_name,
    },
};

/// Tests get longer, because a busy computer can take seconds to start a script.
const PROBE_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(if cfg!(test) { 60 } else { 5 });
const DIRECTORY: &str = "model-environment";
const DOWNLOADS: &str = "model-environment/downloads";
const MANIFEST: &str = "model-environment/tools-v3.json";
/// Earlier versions used other Pythons, but the same uv.
const FORMER_MANIFESTS: [&str; 2] = [
    "model-environment/tools-v2.json",
    "model-environment/tools-v1.json",
];
/// The Python of every model backend: the newest one for which all of them have
/// packages. Change it together with the requirements in `runtimes/`.
pub(crate) const PYTHON: &str = "3.13";

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct ModelEnvironmentStatus {
    /// The service is still probing local tools; other fields reflect the last saved selection.
    #[serde(default)]
    pub detecting: bool,
    pub ready: bool,
    /// The Python version that every model backend uses.
    pub python_version: String,
    pub python_found: bool,
    pub uv_found: bool,
}

#[derive(Default, Deserialize, Serialize)]
struct Tools {
    uv: Option<PathBuf>,
    python: Option<PathBuf>,
    #[serde(default)]
    account_tools_ready: bool,
}

pub(crate) struct ModelEnvironment {
    directory: PathBuf,
    tools: Tools,
}

impl ModelEnvironment {
    pub(crate) fn status(root: &Path) -> ModelEnvironmentStatus {
        let tools = read_selected_tools(root).unwrap_or_default();
        ModelEnvironmentStatus {
            detecting: false,
            ready: tools.ready(&root.join(DIRECTORY)),
            python_version: PYTHON.into(),
            python_found: tools.python.is_some(),
            uv_found: tools.uv.is_some(),
        }
    }

    pub(crate) fn load(root: &Path) -> Option<Self> {
        let directory = fs::canonicalize(root).ok()?.join(DIRECTORY);
        let tools = read_selected_tools(root)?;
        tools.ready(&directory).then_some(Self { directory, tools })
    }

    pub(crate) fn require(root: &Path) -> CoreResult<Self> {
        Self::load(root).ok_or_else(|| CoreError::OperationUnavailable(
            "Set up Python and uv in Studio → Settings → Environment first (CLI: meshharbor engine runtime setup-environment --confirmed).".into(),
        ))
    }

    pub(crate) fn uv(&self) -> &Path {
        self.tools.uv.as_deref().expect("prepared uv executable")
    }

    pub(crate) fn python(&self) -> &Path {
        self.tools
            .python
            .as_deref()
            .expect("prepared Python interpreter")
    }

    /// One cache for all backends, because they share most large packages.
    pub(crate) fn uv_cache(&self) -> PathBuf {
        self.directory.join("uv-cache")
    }

    pub(crate) fn hf_python(&self) -> PathBuf {
        hf_python(&self.directory)
    }

    pub(crate) fn hf_cli(&self) -> PathBuf {
        hf_cli(&self.directory)
    }

    pub(crate) fn detect(root: &Path) -> CoreResult<ModelEnvironmentStatus> {
        let root = prepare_directories(root)?;
        let previous = read_selected_tools(&root).unwrap_or_default();
        let former = FORMER_MANIFESTS
            .iter()
            .filter_map(|manifest| read_tools(&root, manifest)?.uv);
        let preferred_uv =
            env::var_os("MESHHARBOR_UV").and_then(|path| std::path::absolute(path).ok());
        let uv_sources = preferred_uv
            .into_iter()
            .chain(previous.uv.iter().cloned())
            .chain([managed_executable(&root.join(DOWNLOADS))])
            .chain(former)
            .chain([managed_executable(&root)])
            .chain(uv_candidates());
        let execution = JobExecution::default().with_timeout(PROBE_TIMEOUT);
        detect_tools(&root, uv_sources, &previous, execution, || {
            python_candidates(&root).collect()
        })?;
        Ok(Self::status(&root))
    }

    pub(crate) fn prepare(
        root: &Path,
        execution: JobExecution<'_>,
    ) -> CoreResult<ModelEnvironmentStatus> {
        execution.stage("prepare_runtime")?;
        let root = prepare_directories(root)?;
        let mut tools = if let Some(tools) = read_selected_tools(&root) {
            tools
        } else {
            Self::detect(&root)?;
            read_selected_tools(&root).unwrap_or_default()
        };
        let directory = root.join(DIRECTORY);
        if tools.ready(&directory) {
            return Ok(Self::status(&root));
        }
        Self::prepare_missing(&root, &mut tools, execution)
    }

    fn prepare_missing(
        root: &Path,
        tools: &mut Tools,
        execution: JobExecution<'_>,
    ) -> CoreResult<ModelEnvironmentStatus> {
        let downloads = root.join(DOWNLOADS);
        let directory = root.join(DIRECTORY);
        if tools.python.is_none() {
            tools.account_tools_ready = false;
        }
        let uv = match &tools.uv {
            Some(uv) => uv.clone(),
            None => download_uv_tracked(&downloads, execution)?,
        };
        tools.uv = Some(uv.clone());
        let find_downloaded = || -> CoreResult<Option<PathBuf>> {
            let path = find_python(root, &uv, true, execution)?;
            Ok(path
                .filter(|path| downloaded_python(&downloads, path) && python_is_usable(root, path)))
        };
        execution.stage("prepare_python")?;
        if tools.python.is_none() {
            tools.python = find_downloaded()?;
        }
        if tools.python.is_none() {
            execution.stage("install_python")?;
            let mut install = network_tool_command(root, &uv);
            install.args(["python", "install", "--no-bin", PYTHON]);
            execution.visible(install, "Could not install Python")?;
            tools.python = find_downloaded()?;
            if tools.python.is_none() {
                return Err(CoreError::OperationUnavailable(format!(
                    "uv did not return a usable Python {PYTHON} interpreter."
                )));
            }
        }
        write_tools(root, tools)?;
        if !tools.ready(&directory) {
            let install = || {
                execution.stage("install_account_tools")?;
                // It may have been made with another Python.
                let environment = format!("{DIRECTORY}/huggingface");
                remove_managed_directories(root, &[&environment])?;
                let mut venv = tool_command(root, &uv);
                venv.args([
                    "venv",
                    "--no-project",
                    "--allow-existing",
                    "--no-python-downloads",
                    "--python",
                ])
                .arg(tools.python.as_ref().expect("prepared Python interpreter"))
                .arg(directory.join("huggingface"));
                execution.visible(
                    venv,
                    "Could not prepare the shared Hugging Face environment",
                )?;

                let mut pip = network_tool_command(root, &uv);
                pip.args(["pip", "install", "--no-python-downloads", "--python"])
                    .arg(hf_python(&directory))
                    .args([
                        "--default-index",
                        "https://pypi.org/simple",
                        "--only-binary",
                        ":all:",
                        PACKAGE,
                    ]);
                execution.visible(pip, "Could not install the shared Hugging Face tool")
            };
            let verify = |(): &()| {
                execution.stage("verify_environment")?;
                execution
                    .capture(
                        tool_command(root, &hf_cli(&directory))
                            .env("HF_HUB_OFFLINE", "1")
                            .arg("--help"),
                        "Could not verify the shared Hugging Face tool",
                    )
                    .map(drop)
            };
            account_tools_marker(root).install(execution, install, verify)?;
            tools.account_tools_ready = true;
            execution.begin_commit()?;
            write_tools(root, tools)?;
        }
        Ok(Self::status(root))
    }
}

impl Tools {
    fn ready(&self, directory: &Path) -> bool {
        self.account_tools_ready
            && self.uv.is_some()
            && self.python.is_some()
            && hf_python(directory).is_file()
            && hf_cli(directory).is_file()
    }
}

#[cfg(test)]
impl ModelEnvironment {
    pub(crate) fn fixture(directory: &Path) -> Self {
        Self {
            directory: directory.to_path_buf(),
            tools: Tools {
                uv: Some(directory.join("uv")),
                python: Some(directory.join("python")),
                account_tools_ready: true,
            },
        }
    }
}

fn prepare_directories(root: &Path) -> CoreResult<PathBuf> {
    let root = fs::canonicalize(root)?;
    for relative in [
        DIRECTORY,
        DOWNLOADS,
        "model-environment/downloads/python",
        "model-environment/home",
        "model-environment/uv-cache",
        "model-environment/huggingface",
    ] {
        managed_directory(&root, relative)?;
    }
    fs::create_dir_all(root.join(DOWNLOADS).join("python"))?;
    fs::create_dir_all(root.join(DIRECTORY).join("home"))?;
    Ok(root)
}

fn read_tools(root: &Path, manifest: &str) -> Option<Tools> {
    if managed_file_size(root, manifest)
        .ok()
        .flatten()
        .is_none_or(|size| size >= 8192)
    {
        return None;
    }
    serde_json::from_slice(&fs::read(root.join(manifest)).ok()?).ok()
}

fn read_selected_tools(root: &Path) -> Option<Tools> {
    let downloads = fs::canonicalize(root).ok()?.join(DOWNLOADS);
    let mut tools = read_tools(root, MANIFEST)?;
    if !managed_directory(root, DOWNLOADS).ok()? {
        return Some(Tools::default());
    }
    for path in [&mut tools.uv, &mut tools.python] {
        if path.as_ref().is_some_and(|path| {
            !path.starts_with(&downloads)
                || path
                    .components()
                    .any(|component| component == Component::ParentDir)
                || !is_executable(path)
        }) {
            *path = None;
        }
    }
    Some(tools)
}

fn write_tools(root: &Path, tools: &Tools) -> CoreResult<()> {
    managed_file_size(root, MANIFEST)?;
    let staged = root
        .join(DIRECTORY)
        .join(format!(".tools-{}.json", Uuid::new_v4()));
    fs::write(&staged, serde_json::to_vec(tools)?)?;
    if let Err(error) = fs::rename(&staged, root.join(MANIFEST)) {
        let _ = fs::remove_file(staged);
        return Err(error.into());
    }
    Ok(())
}

fn tool_command(root: &Path, program: &Path) -> Command {
    let directory = root.join(DIRECTORY);
    let mut command = isolated_command(program);
    command
        .current_dir(&directory)
        .stdin(Stdio::null())
        .env(
            "PATH",
            env::join_paths(local_tool_dirs()).unwrap_or_default(),
        )
        .env("HOME", directory.join("home"))
        .env("UV_PYTHON_INSTALL_DIR", root.join(DOWNLOADS).join("python"))
        .env("UV_CACHE_DIR", directory.join("uv-cache"))
        .env("UV_NO_CONFIG", "1");
    command
}

fn network_tool_command(root: &Path, program: &Path) -> Command {
    let mut command = tool_command(root, program);
    command.envs(network_variables());
    command
}

fn find_python(
    root: &Path,
    uv: &Path,
    managed: bool,
    execution: JobExecution<'_>,
) -> CoreResult<Option<PathBuf>> {
    let mut command = tool_command(root, uv);
    if !managed {
        command
            .env_remove("HOME")
            .env_remove("UV_PYTHON_INSTALL_DIR");
        command.envs(inherited(&[
            "HOME",
            "USERPROFILE",
            "APPDATA",
            "LOCALAPPDATA",
            "XDG_DATA_HOME",
            "UV_PYTHON_INSTALL_DIR",
        ]));
    }
    command.args([
        "python",
        "find",
        "--system",
        "--offline",
        "--no-project",
        "--no-python-downloads",
    ]);
    if managed {
        command.arg("--managed-python");
    }
    command.arg(format!("cpython@{PYTHON}"));
    match execution.capture(&mut command, "Could not locate Python") {
        Ok(output) => {
            let path = PathBuf::from(output);
            if !path.is_absolute() || !is_executable(&path) {
                return Ok(None);
            }
            Ok(if managed {
                fs::canonicalize(path).ok()
            } else {
                Some(path)
            })
        }
        Err(CoreError::Cancelled) => Err(CoreError::Cancelled),
        Err(_) => Ok(None),
    }
}

fn downloaded_python(downloads: &Path, path: &Path) -> bool {
    path.starts_with(downloads.join("python"))
}

fn detect_tools(
    root: &Path,
    uv_sources: impl IntoIterator<Item = PathBuf>,
    previous: &Tools,
    execution: JobExecution<'_>,
    fallback_python: impl Fn() -> Vec<PathBuf>,
) -> CoreResult<()> {
    let downloads = root.join(DOWNLOADS);
    // On a busy machine a probe can run out of time. That must not replace or
    // discard a tool that an earlier probe accepted.
    let uv_usable = |path: &Path| match uv_is_usable(root, path, execution) {
        Some(usable) => usable,
        None => previous.uv.as_deref() == Some(path),
    };
    let uv = select_tool(
        uv_sources,
        &downloads,
        &downloads.join(uv_executable_name()),
        uv_usable,
    );
    let alias = downloads.join(python_binary_name(&format!("python{PYTHON}")));
    let usable = |path: &Path| match probe_python(root, path, execution) {
        Some(usable) => usable,
        None => previous.python.as_deref() == Some(path),
    };
    let find = |managed| {
        find_python(root, uv.as_ref()?, managed, execution)
            .ok()
            .flatten()
    };
    let select = |sources: &mut dyn Iterator<Item = PathBuf>| {
        select_tool(sources, &downloads, &alias, usable)
    };
    let python = select(&mut previous.python.iter().cloned())
        .or_else(|| {
            let downloaded = find(true).filter(|path| downloaded_python(&downloads, path));
            let external = std::iter::once_with(|| find(false)).flatten();
            select(&mut downloaded.into_iter().chain(external))
        })
        .or_else(|| select(&mut fallback_python().into_iter()));
    let mut tools = Tools {
        uv,
        python,
        account_tools_ready: false,
    };
    let directory = root.join(DIRECTORY);
    tools.account_tools_ready = tools.python.is_some()
        && hf_python(&directory).is_file()
        && hf_cli(&directory).is_file()
        && account_tools_marker(root).state() == EnvironmentState::Current
        && probe_account_tools(root, execution) != Probe::Failed;
    write_tools(root, &tools)
}

fn select_tool(
    candidates: impl IntoIterator<Item = PathBuf>,
    downloads: &Path,
    alias: &Path,
    usable: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    for candidate in candidates {
        if !candidate.is_absolute() || !is_executable(&candidate) || !usable(&candidate) {
            continue;
        }
        if candidate.starts_with(downloads) {
            return Some(candidate);
        }
        if link_executable(&candidate, alias).is_ok() {
            if usable(alias) {
                return Some(alias.to_path_buf());
            }
            let _ = fs::remove_file(alias);
        }
    }
    None
}

fn link_executable(target: &Path, link: &Path) -> io::Result<()> {
    match fs::symlink_metadata(link) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            if fs::read_link(link)? == target {
                return Ok(());
            }
            fs::remove_file(link)?;
        }
        Ok(_) => return Err(io::ErrorKind::AlreadyExists.into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    symlink_file(target, link)
}

fn python_candidates(root: &Path) -> impl Iterator<Item = PathBuf> {
    let names = [
        python_binary_name(&format!("python{PYTHON}")),
        python_binary_name("python3"),
        python_binary_name("python"),
    ];
    let install_roots = [
        Some(root.join(DOWNLOADS).join("python")),
        Some(root.join(DIRECTORY).join("python")),
        env::var_os("UV_PYTHON_INSTALL_DIR").map(PathBuf::from),
        env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share")))
            .map(|directory| directory.join("uv/python")),
    ];
    let prefix = format!("cpython-{PYTHON}.");
    let interpreter = if cfg!(windows) {
        PathBuf::from("python.exe")
    } else {
        PathBuf::from(format!("bin/python{PYTHON}"))
    };
    let managed = install_roots
        .into_iter()
        .flatten()
        .filter(|path| path.is_absolute())
        .filter_map(|path| fs::read_dir(path).ok())
        .flatten()
        .filter_map(Result::ok)
        .filter(move |entry| entry.file_name().to_string_lossy().starts_with(&prefix))
        .map(move |entry| entry.path().join(&interpreter));
    let system = local_tool_dirs()
        .into_iter()
        .filter(|path| !(cfg!(windows) && path.ends_with("WindowsApps")))
        .flat_map(move |directory| {
            names
                .clone()
                .into_iter()
                .map(move |name| directory.join(name))
        })
        .filter(|path| !(cfg!(target_os = "macos") && path == Path::new("/usr/bin/python3")))
        .chain(
            env::var_os("LOCALAPPDATA")
                .filter(|_| cfg!(windows))
                .map(|base| {
                    PathBuf::from(base).join(format!(
                        "Programs/Python/Python{}/python.exe",
                        PYTHON.replace('.', "")
                    ))
                }),
        );
    managed.chain(system)
}

/// Whether uv works and can install a private Python; `None` if it did not
/// answer in time.
fn uv_is_usable(root: &Path, path: &Path, execution: JobExecution<'_>) -> Option<bool> {
    let version = execution.probe(tool_command(root, path).arg("--version"));
    if version == Probe::TimedOut {
        return None;
    }
    let install = ["python", "install", "--offline", "--no-bin", "--help"];
    if !matches!(version, Probe::Passed(output) if output.starts_with("uv ")) {
        return Some(false);
    }
    match execution.probe(tool_command(root, path).args(install)) {
        Probe::Passed(_) => Some(true),
        Probe::Failed => Some(false),
        Probe::TimedOut => None,
    }
}

fn probe_account_tools(root: &Path, execution: JobExecution<'_>) -> Probe {
    execution.probe(
        tool_command(root, &hf_cli(&root.join(DIRECTORY)))
            .env("HF_HUB_OFFLINE", "1")
            .arg("--help"),
    )
}

/// Records what the shared Hugging Face tool was installed from.
fn account_tools_marker(root: &Path) -> InstallMarker {
    InstallMarker::new(
        &root.join(DIRECTORY),
        &[PYTHON.as_bytes(), PACKAGE.as_bytes()],
    )
}

fn python_is_usable(root: &Path, path: &Path) -> bool {
    let execution = JobExecution::default().with_timeout(PROBE_TIMEOUT);
    probe_python(root, path, execution) == Some(true)
}

/// Whether an interpreter has the wanted version and architecture; `None` if it
/// did not answer in time.
fn probe_python(root: &Path, path: &Path, execution: JobExecution<'_>) -> Option<bool> {
    let output = match execution.probe(
        tool_command(root, path).args(["-I", "-c",
            "import platform, struct, sys; print(sys.implementation.name, '%d.%d' % sys.version_info[:2], platform.machine().lower(), struct.calcsize('P'), sys.prefix == sys.base_prefix)"]),
    ) {
        Probe::Passed(output) => output,
        Probe::Failed => return Some(false),
        Probe::TimedOut => return None,
    };
    let arch = env::consts::ARCH;
    let mut fields = output.split_whitespace();
    Some(
        fields.next() == Some("cpython")
            && fields.next() == Some(PYTHON)
            && fields.next().is_some_and(|machine| {
                machine == arch
                    || matches!(
                        (machine, arch),
                        ("amd64", "x86_64") | ("arm64", "aarch64") | ("i386" | "i686", "x86")
                    )
            })
            && fields
                .next()
                .is_some_and(|width| width.parse::<usize>() == Ok(std::mem::size_of::<usize>()))
            && fields.next() == Some("True"),
    )
}

fn python_binary_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_owned()
    }
}

fn hf_python(directory: &Path) -> PathBuf {
    directory.join("huggingface").join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    })
}

fn hf_cli(directory: &Path) -> PathBuf {
    directory.join("huggingface").join(if cfg!(windows) {
        "Scripts/hf.exe"
    } else {
        "bin/hf"
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OperationCore, OptionalPackage, RuntimeJobKind, backend::BACKENDS};

    #[cfg(unix)]
    #[test]
    fn startup_links_compatible_tools_and_explicit_setup_downloads_only_missing_python() {
        use std::os::unix::fs::PermissionsExt;

        let root = env::temp_dir().join(format!("meshharbor-python-reuse-{}", Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let root = prepare_directories(&root).unwrap();
        let directory = root.join(DIRECTORY);
        let downloads = root.join(DOWNLOADS);
        let local = root.join("local-bin");
        fs::create_dir(&local).unwrap();
        let put_script = |path: &Path, content: &str| {
            fs::write(path, content).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        };
        let python_script = |version| {
            format!(
                "#!/bin/sh\necho 'cpython {version} {} {} True'\n",
                env::consts::ARCH,
                std::mem::size_of::<usize>(),
            )
        };
        let found = local.join("python3.13");
        put_script(&found, &python_script("3.12"));
        put_script(&local.join("downloaded-python"), &python_script("3.13"));
        let uv = local.join("uv");
        put_script(
            &uv,
            r#"#!/bin/sh
set -eu
local_bin="$PWD/../local-bin"
for argument; do request="$argument"; done
case "$*" in
    --version) echo "uv fixture" ;;
    "python install --offline --no-bin --help") exit 0 ;;
    "python find "*" --managed-python cpython@"*)
        version="${request#cpython@}"
        path="$UV_PYTHON_INSTALL_DIR/cpython-$version.1-fixture/bin/python$version"
        test -f "$path" && echo "$path"
        ;;
    "python find "*" cpython@"*)
        version="${request#cpython@}"
        echo "$local_bin/python$version"
        ;;
    "python install --no-bin 3.13")
        echo "$*" >> "$PWD/installs"
        path="$UV_PYTHON_INSTALL_DIR/cpython-3.13.1-fixture/bin"
        mkdir -p "$path"
        cp "$local_bin/downloaded-python" "$path/python3.13"
        ;;
    "venv "*)
        test ! -e "$7/old"
        mkdir -p "$7/bin"
        cp "$6" "$7/bin/python"
        printf '#!/bin/sh\nexit 0\n' > "$7/bin/hf"
        chmod +x "$7/bin/hf"
        ;;
    "pip install "*) ;;
    *) exit 1 ;;
esac
"#,
        );
        let detect = || {
            let execution = JobExecution::default().with_timeout(PROBE_TIMEOUT);
            detect_tools(&root, [uv.clone()], &Tools::default(), execution, Vec::new).unwrap();
            ModelEnvironment::status(&root)
        };
        // A Python of another version is not used, whatever its name says.
        let status = detect();
        assert!(status.uv_found && !status.python_found && !status.ready);
        assert!(!directory.join("installs").exists());
        assert!(!hf_cli(&directory).exists());
        assert_eq!(fs::canonicalize(downloads.join("uv")).unwrap(), uv);

        fs::create_dir_all(directory.join("huggingface/old")).unwrap();
        for _ in 0..2 {
            assert!(
                ModelEnvironment::prepare(&root, Default::default())
                    .unwrap()
                    .ready
            );
            let environment = ModelEnvironment::require(&root).unwrap();
            assert_eq!(environment.uv(), downloads.join("uv"));
            assert!(environment.python().starts_with(downloads.join("python")));
        }
        assert_eq!(
            fs::read_to_string(directory.join("installs")).unwrap(),
            "python install --no-bin 3.13\n"
        );

        // A matching Python that is already there is linked instead.
        fs::remove_dir_all(downloads.join("python")).unwrap();
        put_script(&found, &python_script("3.13"));
        assert!(detect().ready);
        let link = downloads.join("python3.13");
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(fs::canonicalize(&link).unwrap(), found);
        fs::remove_file(found).unwrap();
        assert!(!ModelEnvironment::status(&root).ready);
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn every_model_install_requires_shared_tools_and_a_saved_account() {
        let directory = env::temp_dir().join(format!("meshharbor-shared-tools-{}", Uuid::new_v4()));
        let core = OperationCore::open(&directory).unwrap();
        let root = fs::canonicalize(&directory).unwrap();
        let environment = root.join(DIRECTORY);
        let jobs = BACKENDS
            .iter()
            .map(|backend| RuntimeJobKind::InstallModel(backend.id))
            .chain([
                RuntimeJobKind::InstallPackage("pixal3d-cuda", OptionalPackage::Multiview),
                RuntimeJobKind::InstallPackage("pixal3d-mlx", OptionalPackage::Camera),
            ])
            .collect::<Vec<_>>();
        assert!(!ModelEnvironment::status(&root).ready);
        for &job in &jobs {
            assert!(
                core.validate_runtime_job(job)
                    .unwrap_err()
                    .to_string()
                    .contains("Settings → Environment")
            );
        }
        core.validate_runtime_job(RuntimeJobKind::EnvironmentSetup)
            .unwrap();

        let tools = Tools {
            uv: Some(root.join(DOWNLOADS).join("uv-fixture")),
            python: Some(root.join(DOWNLOADS).join("python/3.13/bin/python")),
            account_tools_ready: true,
        };
        let provisioned = ModelEnvironment {
            directory: environment,
            tools,
        };
        for path in [
            provisioned.uv(),
            provisioned.python(),
            &provisioned.hf_python(),
            &provisioned.hf_cli(),
        ] {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"tool fixture").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
            }
        }
        fs::write(
            root.join(MANIFEST),
            serde_json::to_vec(&provisioned.tools).unwrap(),
        )
        .unwrap();
        assert!(ModelEnvironment::status(&root).ready);
        for &job in &jobs {
            assert!(
                core.validate_runtime_job(job)
                    .unwrap_err()
                    .to_string()
                    .contains("Sign in to Hugging Face")
            );
        }
        fs::remove_file(provisioned.python()).unwrap();
        assert!(!ModelEnvironment::status(&root).ready);
        drop(core);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn tool_downloads_use_the_configured_proxy_but_probes_do_not() {
        use crate::command_env::tests::{assert_offline, assert_online, behind_a_proxy};
        if !behind_a_proxy(
            "model_environment::tests::tool_downloads_use_the_configured_proxy_but_probes_do_not",
        ) {
            return;
        }
        let root = Path::new("/data");
        assert_online(&network_tool_command(root, Path::new("/uv")));
        assert_offline(&tool_command(root, Path::new("/uv")));
    }

    #[cfg(unix)]
    #[test]
    fn a_slow_probe_keeps_working_tools_and_an_interrupted_install_does_not_count() {
        use std::{os::unix::fs::PermissionsExt, time::Duration};

        let root = env::temp_dir().join(format!("meshharbor-slow-probe-{}", Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let root = prepare_directories(&root).unwrap();
        let directory = root.join(DIRECTORY);
        let downloads = root.join(DOWNLOADS);
        let mut selected = Tools {
            uv: Some(downloads.join("uv-fixture")),
            python: Some(downloads.join("python/python3.13")),
            account_tools_ready: true,
        };
        // Every tool reads its working directory for a request to be slow.
        let put_script = |path: &Path, output: &str| {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(
                path,
                format!("#!/bin/sh\n[ ! -e slow ] || sleep 4\necho '{output}'\n"),
            )
            .unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        };
        put_script(selected.uv.as_ref().unwrap(), "uv fixture");
        let identity = format!(
            "cpython {PYTHON} {} {} True",
            env::consts::ARCH,
            std::mem::size_of::<usize>()
        );
        put_script(selected.python.as_ref().unwrap(), &identity);
        put_script(&hf_python(&directory), "python");
        put_script(&hf_cli(&directory), "hf");
        let detect = |timeout: Duration| {
            let previous = read_selected_tools(&root).unwrap();
            let execution = JobExecution::default().with_timeout(timeout);
            detect_tools(&root, previous.uv.clone(), &previous, execution, Vec::new).unwrap();
            ModelEnvironment::status(&root).ready
        };

        let install = || {
            account_tools_marker(&root)
                .install(JobExecution::default(), || Ok(()), |()| Ok(()))
                .unwrap();
        };
        write_tools(&root, &selected).unwrap();
        assert!(!detect(PROBE_TIMEOUT), "installed by an earlier version");
        install();
        assert!(detect(PROBE_TIMEOUT));
        fs::write(directory.join("slow"), "").unwrap();
        assert!(detect(Duration::from_millis(500)));
        fs::remove_file(directory.join("slow")).unwrap();
        assert!(detect(PROBE_TIMEOUT));

        // Older versions stored the timeout as a permanent failure.
        selected.account_tools_ready = false;
        write_tools(&root, &selected).unwrap();
        assert!(detect(PROBE_TIMEOUT));

        account_tools_marker(&root).invalidate().unwrap();
        assert!(!detect(PROBE_TIMEOUT));
        put_script(&hf_cli(&directory), "hf");
        install();
        assert!(detect(PROBE_TIMEOUT));
        fs::write(hf_cli(&directory), "#!/bin/sh\nexit 1\n").unwrap();
        assert!(!detect(PROBE_TIMEOUT));
        fs::remove_dir_all(root).unwrap();
    }
}
