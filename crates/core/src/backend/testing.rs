//! Installed backends made of placeholder files, for tests.

use std::{
    fs,
    path::{Path, PathBuf},
};

use super::{Backend, ManagedRuntime};
use crate::job_execution::JobExecution;

/// Install a backend whose Python is a shell script. Files whose size is checked
/// have that size, but take no space.
pub(crate) fn install_fake(
    data_root: &Path,
    backend: &'static Backend,
    script: &str,
) -> ManagedRuntime {
    let runtime = ManagedRuntime::new(data_root, backend);
    runtime.claim().unwrap();
    put_script(&runtime.python(), script);
    runtime.write_source().unwrap();
    runtime
        .marker()
        .install(JobExecution::default(), || Ok(()), |()| Ok(()))
        .unwrap();
    for file in runtime.missing_model_files() {
        put_file(&file);
    }
    assert_eq!(runtime.missing(), Vec::<String>::new());
    runtime
}

pub(crate) fn put_file(path: &PathBuf) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, "fixture").unwrap();
}

pub(crate) fn put_script(path: &Path, script: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, format!("#!/bin/sh\n{script}")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }
}
