//! Finds the Blender installed on this computer and runs it in the background.

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use serde::Deserialize;

use crate::job_execution::{JobExecution, Probe};

const PROBE: &str = r#"import bpy, json; print("MESHHARBOR_BLENDER:" + json.dumps({"version": bpy.app.version, "addons": bpy.utils.user_resource("SCRIPTS", path="addons"), "config": bpy.utils.user_resource("CONFIG")}))"#;

pub struct Blender {
    pub executable: PathBuf,
    pub version: [u16; 3],
    pub addons: PathBuf,
    pub config: PathBuf,
}

#[derive(Deserialize)]
struct Location {
    version: [u16; 3],
    addons: PathBuf,
    config: PathBuf,
}

/// Blender without a window. It reports a failed script as a failed command, and
/// never runs scripts that are saved in a file.
pub fn blender_command(executable: &Path) -> Command {
    let mut command = Command::new(executable);
    command.args([
        "--background",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
    ]);
    command.env_remove("MESHHARBOR_API_TOKEN");
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x08000000);
    command
}

/// The first supported installation, which is version 4.2 or later.
pub fn find_blender() -> Option<Blender> {
    blender_candidates()
        .into_iter()
        .take(12)
        .find_map(|executable| {
            let mut command = blender_command(&executable);
            command.args(["--factory-startup", "--python-expr", PROBE]);
            let probe = JobExecution::default().with_timeout(Duration::from_secs(5));
            let Probe::Passed(output) = probe.probe(&mut command) else {
                return None;
            };
            let location: Location = output.lines().find_map(|line| {
                serde_json::from_str(line.strip_prefix("MESHHARBOR_BLENDER:")?).ok()
            })?;
            (location.version >= [4, 2, 0]
                && location.addons.is_absolute()
                && location.config.is_absolute())
            .then_some(Blender {
                executable,
                version: location.version,
                addons: location.addons,
                config: location.config,
            })
        })
}

fn blender_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let executable = if cfg!(windows) {
        "blender.exe"
    } else {
        "blender"
    };
    let mut add = |path: PathBuf| {
        if path.is_absolute() && path.is_file() && !candidates.contains(&path) {
            candidates.push(path);
        }
    };
    if let Some(path) = env::var_os("PATH") {
        for directory in env::split_paths(&path) {
            add(directory.join(executable));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut directories = vec![PathBuf::from("/Applications")];
        if let Some(home) = env::var_os("HOME") {
            directories.push(PathBuf::from(home).join("Applications"));
        }
        for directory in directories {
            add(directory.join("Blender.app/Contents/MacOS/Blender"));
            for bundle in installation_directories(&directory, "blender") {
                add(bundle.join("Contents/MacOS/Blender"));
            }
        }
    }
    #[cfg(windows)]
    for directory in ["ProgramFiles", "ProgramW6432"] {
        if let Some(base) = env::var_os(directory) {
            let base = PathBuf::from(base).join("Blender Foundation");
            for installation in installation_directories(&base, "blender") {
                add(installation.join(executable));
            }
        }
    }
    #[cfg(all(not(windows), not(target_os = "macos")))]
    for path in [
        "/usr/bin/blender",
        "/usr/local/bin/blender",
        "/snap/bin/blender",
    ] {
        add(PathBuf::from(path));
    }
    candidates
}

#[cfg(any(target_os = "macos", windows))]
fn installation_directories(base: &Path, prefix: &str) -> Vec<PathBuf> {
    let mut installations: Vec<_> = std::fs::read_dir(base)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .to_ascii_lowercase()
                .starts_with(prefix)
        })
        .map(|entry| entry.path())
        .collect();
    installations.sort_unstable_by(|left, right| right.cmp(left));
    installations
}
