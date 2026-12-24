//! The Pixal3D source that is embedded in this binary, and whether an
//! environment that is already installed was built from it.

use std::path::Path;

use crate::{
    CoreError, CoreResult,
    install_marker::{EnvironmentState, InstallMarker, digest},
    model_storage::write_atomically,
};

type EmbeddedFile = (&'static str, &'static [u8]);

pub(crate) struct BundledSource {
    files: &'static [EmbeddedFile],
    /// The files that decide which packages the environment contains. Any other
    /// file can be replaced without installing anything.
    dependencies: &'static [&'static str],
}

pub(crate) const PIXAL3D_MLX: BundledSource = BundledSource {
    files: crate::runtime_bundle::PIXAL3D_MLX_FILES,
    dependencies: &["upstream/pyproject.toml", "upstream/uv.lock"],
};

pub(crate) const PIXAL3D_CUDA: BundledSource = BundledSource {
    files: crate::runtime_bundle::PIXAL3D_CUDA_FILES,
    dependencies: &["managed/pyproject.toml", "upstream/pyproject.toml"],
};

impl BundledSource {
    fn dependency_files(&self) -> impl Iterator<Item = EmbeddedFile> {
        self.files
            .iter()
            .copied()
            .filter(|(relative, _)| self.dependencies.contains(relative))
    }

    pub(crate) fn dependency_digest(&self) -> String {
        digest(
            &self
                .dependency_files()
                .map(|(_, contents)| contents)
                .collect::<Vec<_>>(),
        )
    }

    pub(crate) fn marker(&self, runtime_root: &Path) -> InstallMarker {
        InstallMarker::new(runtime_root, &[self.dependency_digest().as_bytes()])
    }

    /// Whether the installed packages are the ones this version needs. Without
    /// a record, the source copy beside the environment tells which version
    /// installed it.
    pub(crate) fn environment_is_current(&self, runtime_root: &Path) -> bool {
        match self.marker(runtime_root).state() {
            EnvironmentState::Current => true,
            EnvironmentState::Unrecorded => self.dependency_files().all(|(relative, contents)| {
                has_contents(&runtime_root.join("source").join(relative), contents)
            }),
            EnvironmentState::Incomplete | EnvironmentState::Stale => false,
        }
    }

    /// Bring the private source copy up to this version. This may run while
    /// other generations read the same files, so each one is replaced whole.
    pub(crate) fn materialize(&self, runtime_root: &Path) -> CoreResult<()> {
        std::fs::create_dir_all(runtime_root)?;
        if !self.environment_is_current(runtime_root) {
            // The new files must not make an older environment look current.
            self.marker(runtime_root).invalidate()?;
        }
        self.materialize_where(runtime_root, |_| true)
    }

    pub(crate) fn materialize_where(
        &self,
        runtime_root: &Path,
        include: impl Fn(&str) -> bool,
    ) -> CoreResult<()> {
        for (relative, contents) in self.files.iter().copied() {
            let target = runtime_root.join("source").join(relative);
            if !include(relative) || has_contents(&target, contents) {
                continue;
            }
            let parent = target.parent().ok_or_else(|| {
                CoreError::OperationUnavailable(
                    "Embedded backend file has no parent directory.".into(),
                )
            })?;
            std::fs::create_dir_all(parent)?;
            write_atomically(&target, contents)?;
        }
        Ok(())
    }
}

fn has_contents(path: &Path, contents: &[u8]) -> bool {
    path.is_file() && std::fs::read(path).is_ok_and(|current| current == contents)
}
