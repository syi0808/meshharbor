//! Reuses pinned files from the Hugging Face cache that other tools share.

use std::{
    env, fs, io,
    path::{Component, Path, PathBuf},
};

use crate::{
    CoreError, CoreResult,
    job_execution::JobExecution,
    model_storage::{is_real_directory, symlink_file},
};

pub(crate) fn shared_hub_cache() -> Option<PathBuf> {
    let configured_path = |key| {
        let path = PathBuf::from(env::var_os(key)?);
        if let Ok(relative) = path.strip_prefix("~") {
            Some(PathBuf::from(env::var_os("HOME")?).join(relative))
        } else {
            path.is_absolute().then_some(path)
        }
    };
    configured_path("HF_HUB_CACHE")
        .or_else(|| configured_path("HUGGINGFACE_HUB_CACHE"))
        .or_else(|| configured_path("HF_HOME").map(|home| home.join("hub")))
        .or_else(|| {
            let cache = configured_path("XDG_CACHE_HOME")
                .or_else(|| configured_path("HOME").map(|home| home.join(".cache")))?;
            Some(cache.join("huggingface/hub"))
        })
}

/// Where the files of a pinned revision are in a Hugging Face cache.
pub(crate) fn hub_snapshot(hub: &Path, repo: &str, revision: &str) -> PathBuf {
    hub.join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots")
        .join(revision)
}

pub(crate) fn present(path: &Path) -> bool {
    path.metadata()
        .is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
}

pub(crate) fn shared_file(
    hub: &Path,
    repo: &str,
    revision: &str,
    relative: &str,
) -> Option<PathBuf> {
    let snapshot = hub_snapshot(hub, repo, revision);
    let source = snapshot.join(relative).canonicalize().ok()?;
    (present(&source) && snapshot_owns_file(&snapshot, &source)).then_some(source)
}

fn snapshot_owns_file(snapshot: &Path, source: &Path) -> bool {
    source.starts_with(snapshot)
        || snapshot
            .parent()
            .and_then(Path::parent)
            .is_some_and(|repo| {
                source.parent() == Some(repo.join("blobs").as_path())
                    && source
                        .file_name()
                        .is_some_and(|name| !name.to_string_lossy().ends_with(".incomplete"))
            })
}

/// Link the pinned files that the shared cache has, and return the others.
pub(crate) fn link_snapshot_files<'a>(
    scope: &Path,
    destination: &Path,
    shared_cache: Option<&Path>,
    snapshot: (&str, &str),
    files: &[&'a str],
    keep_local: bool,
    execution: JobExecution<'_>,
) -> CoreResult<Vec<&'a str>> {
    let (repo, revision) = snapshot;
    let shared = shared_cache.and_then(|path| path.canonicalize().ok());
    let destination = private_path(scope, destination, shared.as_deref())?;
    let scope = scope.canonicalize()?;
    let mut missing = Vec::new();
    let mut linked = 0;
    for &relative in files {
        execution.checkpoint()?;
        if !normal_path(Path::new(relative)) {
            return Err(CoreError::InvalidInput(
                "Invalid pinned model file path.".into(),
            ));
        }
        let target = destination.join(relative);
        prepare_private_parent(&scope, &target)?;
        let source = shared
            .as_deref()
            .and_then(|hub| shared_file(hub, repo, revision, relative));
        match target.symlink_metadata() {
            Ok(metadata) if metadata.is_symlink() => {
                if let Ok(resolved) = target.canonicalize()
                    && present(&resolved)
                    && (source.as_ref() == Some(&resolved)
                        || (keep_local && snapshot_owns_file(&destination, &resolved)))
                {
                    continue;
                }
                fs::remove_file(&target)?;
            }
            Ok(metadata) if metadata.is_file() => {
                if keep_local {
                    if metadata.len() > 0 {
                        continue;
                    }
                    fs::remove_file(&target)?;
                } else {
                    missing.push(relative);
                    continue;
                }
            }
            Ok(_) => return Err(not_private_file(&target)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        if source.is_some_and(|source| symlink_file(&source, &target).is_ok()) {
            linked += 1;
        } else {
            missing.push(relative);
        }
    }
    execution.note(&format!(
        "{repo}: linked {linked} pinned files from the shared cache; {} files need download or verification.",
        missing.len()
    ))?;
    Ok(missing)
}

fn normal_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && path
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

fn not_private_file(path: &Path) -> CoreError {
    CoreError::OperationUnavailable(format!(
        "Model files must stay in private storage: {}",
        path.display()
    ))
}

fn private_path(scope: &Path, target: &Path, shared: Option<&Path>) -> CoreResult<PathBuf> {
    let relative = target
        .strip_prefix(scope)
        .map_err(|_| not_private_file(target))?;
    if !normal_path(relative) || !is_real_directory(&scope.symlink_metadata()?) {
        return Err(not_private_file(target));
    }
    let path = scope.canonicalize()?.join(relative);
    if shared.is_some_and(|hub| path.starts_with(hub)) {
        return Err(not_private_file(&path));
    }
    Ok(path)
}

fn prepare_private_parent(scope: &Path, target: &Path) -> CoreResult<()> {
    let parent = target.parent().expect("pinned file has a parent");
    let relative = parent.strip_prefix(scope).expect("checked private path");
    let mut directory = scope.to_path_buf();
    for component in relative.components() {
        directory.push(component);
        match fs::symlink_metadata(&directory) {
            Ok(metadata) if !is_real_directory(&metadata) => {
                return Err(not_private_file(&directory));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => fs::create_dir(&directory)?,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use uuid::Uuid;

    #[test]
    fn shared_cache_links_pinned_files_and_repairs_dangling_links() {
        let root = env::temp_dir().join(format!("meshharbor-cache-external-{}", Uuid::new_v4()));
        let runtime = root.join("runtime");
        let weights = runtime.join("weights/model");
        let hub = root.join("shared");
        let repo = "microsoft/TRELLIS-image-large";
        let revision = "reviewed";
        let snapshot = hub_snapshot(&hub, repo, revision);
        let cached = snapshot.join("model.safetensors");
        let other = hub_snapshot(&hub, repo, "different").join("config.json");
        fs::create_dir_all(&runtime).unwrap();
        fs::create_dir_all(&snapshot).unwrap();
        fs::create_dir_all(other.parent().unwrap()).unwrap();
        fs::write(&cached, b"pinned fixture").unwrap();
        fs::write(&other, b"different revision").unwrap();
        symlink(&other, snapshot.join("config.json")).unwrap();
        let prepare = || {
            link_snapshot_files(
                &runtime,
                &weights,
                Some(&hub),
                (repo, revision),
                &["model.safetensors", "config.json"],
                false,
                Default::default(),
            )
        };
        assert_eq!(prepare().unwrap(), ["config.json"]);
        assert_eq!(
            fs::read_link(weights.join("model.safetensors")).unwrap(),
            cached.canonicalize().unwrap()
        );
        fs::remove_file(&cached).unwrap();
        assert_eq!(prepare().unwrap(), ["model.safetensors", "config.json"]);
        assert!(
            weights
                .join("model.safetensors")
                .symlink_metadata()
                .is_err()
        );
        fs::write(weights.join("model.safetensors"), b"private download").unwrap();
        fs::remove_dir_all(runtime).unwrap();
        assert_eq!(fs::read(other).unwrap(), b"different revision");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn linked_destination_directory_is_rejected_before_linking_or_downloading() {
        let root =
            env::temp_dir().join(format!("meshharbor-cache-linked-parent-{}", Uuid::new_v4()));
        let runtime = root.join("runtime");
        let shared = root.join("shared");
        fs::create_dir_all(&runtime).unwrap();
        fs::create_dir_all(&shared).unwrap();
        symlink(&shared, runtime.join("weights")).unwrap();
        assert!(
            link_snapshot_files(
                &runtime,
                &runtime.join("weights"),
                Some(&shared),
                ("owner/model", "reviewed"),
                &["model.safetensors"],
                false,
                Default::default(),
            )
            .is_err()
        );
        assert_eq!(fs::read_dir(&shared).unwrap().count(), 0);
        fs::remove_dir_all(root).unwrap();
    }
}
