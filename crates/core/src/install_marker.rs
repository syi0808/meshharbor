//! One record of whether a managed environment can be used.
//!
//! Installing changes an environment in place, so while that happens, and after
//! it was interrupted, the environment must not count as ready. Every backend
//! goes through the same steps: mark it incomplete, change it, verify it, then
//! record it as complete together with a digest of what it was built from.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    CoreError, CoreResult, hash::hex, job_execution::JobExecution, model_storage::write_atomically,
};

const FILE_NAME: &str = ".meshharbor-environment.json";
const MAX_BYTES: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EnvironmentState {
    /// Installed before MeshHarbor kept this record, or not installed at all.
    /// Each backend decides with the rule it used before.
    Unrecorded,
    /// An installation started and did not finish.
    Incomplete,
    /// Built completely, but from inputs this version no longer uses.
    Stale,
    Current,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Record {
    complete: bool,
    inputs_sha256: String,
}

pub(crate) struct InstallMarker {
    path: PathBuf,
    inputs_sha256: String,
}

impl InstallMarker {
    /// `inputs` is what the environment is built from. When it changes, an
    /// environment recorded with other inputs has to be installed again.
    pub(crate) fn new(environment_root: &Path, inputs: &[&[u8]]) -> Self {
        Self {
            path: environment_root.join(FILE_NAME),
            inputs_sha256: digest(inputs),
        }
    }

    pub(crate) fn state(&self) -> EnvironmentState {
        let record = match self.path.symlink_metadata() {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return EnvironmentState::Unrecorded;
            }
            Ok(entry) if entry.is_file() && entry.len() <= MAX_BYTES => fs::read(&self.path)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Record>(&bytes).ok()),
            _ => None,
        };
        match record {
            Some(record) if !record.complete => EnvironmentState::Incomplete,
            Some(record) if record.inputs_sha256 != self.inputs_sha256 => EnvironmentState::Stale,
            Some(_) => EnvironmentState::Current,
            None => EnvironmentState::Incomplete,
        }
    }

    /// Record that the environment is about to change.
    pub(crate) fn invalidate(&self) -> CoreResult<()> {
        self.write(false)
    }

    /// Change the environment with `install`, check the result with `verify`,
    /// and only then record it as complete.
    pub(crate) fn install<T>(
        &self,
        execution: JobExecution<'_>,
        install: impl FnOnce() -> CoreResult<T>,
        verify: impl FnOnce(&T) -> CoreResult<()>,
    ) -> CoreResult<T> {
        self.invalidate()?;
        let installed = install()?;
        verify(&installed)?;
        execution.checkpoint()?;
        self.write(true)?;
        Ok(installed)
    }

    fn write(&self, complete: bool) -> CoreResult<()> {
        let record = Record {
            complete,
            inputs_sha256: self.inputs_sha256.clone(),
        };
        write_atomically(&self.path, &serde_json::to_vec(&record)?).map_err(CoreError::from)
    }
}

/// A digest that distinguishes the inputs' boundaries as well as their bytes.
pub(crate) fn digest(inputs: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for input in inputs {
        hash.update((input.len() as u64).to_le_bytes());
        hash.update(input);
    }
    hex(&hash.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_finished_and_verified_installation_is_current() {
        let root = std::env::temp_dir().join(format!("install-marker-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let marker = InstallMarker::new(&root, &[b"lock", b"v1"]);
        let run = |install: CoreResult<()>, verify: CoreResult<()>| {
            marker.install(JobExecution::default(), || install, |()| verify)
        };
        assert_eq!(marker.state(), EnvironmentState::Unrecorded);
        run(Ok(()), Ok(())).unwrap();
        assert_eq!(marker.state(), EnvironmentState::Current);
        run(Err(CoreError::Cancelled), Ok(())).unwrap_err();
        assert_eq!(marker.state(), EnvironmentState::Incomplete);
        run(Ok(()), Ok(())).unwrap();
        run(Ok(()), Err(CoreError::Cancelled)).unwrap_err();
        assert_eq!(marker.state(), EnvironmentState::Incomplete);
        run(Ok(()), Ok(())).unwrap();
        let next = InstallMarker::new(&root, &[b"lock", b"v2"]);
        assert_eq!(next.state(), EnvironmentState::Stale);
        fs::write(root.join(FILE_NAME), "{").unwrap();
        assert_eq!(marker.state(), EnvironmentState::Incomplete);
        assert_ne!(digest(&[b"ab", b"c"]), digest(&[b"a", b"bc"]));
        fs::remove_dir_all(root).unwrap();
    }
}
