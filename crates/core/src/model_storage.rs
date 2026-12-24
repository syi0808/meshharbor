use std::{
    fs, io,
    io::{ErrorKind, Read},
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

use crate::{CoreError, CoreResult, hash::hex, job_execution::JobExecution};

/// A new private directory that is removed when it is dropped.
pub(crate) struct StagedDirectory(pub PathBuf);

impl StagedDirectory {
    pub(crate) fn create(parent: &Path, prefix: &str) -> CoreResult<Self> {
        let path = parent.join(format!("{prefix}{}", uuid::Uuid::new_v4()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for StagedDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn managed_directory(root: &Path, relative: &str) -> CoreResult<bool> {
    Ok(inspect_entry(&fs::canonicalize(root)?, relative, Directory)?.is_some())
}

pub(crate) fn managed_file_size(root: &Path, relative: &str) -> CoreResult<Option<u64>> {
    Ok(inspect_entry(&fs::canonicalize(root)?, relative, File)?.map(|entry| entry.size))
}

pub(crate) fn symlink_file(source: &Path, destination: &Path) -> io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::symlink(source, destination);
    #[cfg(windows)]
    return std::os::windows::fs::symlink_file(source, destination);
    #[cfg(not(any(unix, windows)))]
    return Err(ErrorKind::Unsupported.into());
}

/// Replace a file so that readers and a crash see the old or the new contents,
/// never a part.
pub(crate) fn write_atomically(path: &Path, contents: &[u8]) -> io::Result<()> {
    use io::Write;

    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let staged = path.with_file_name(format!(".{name}-{}.tmp", uuid::Uuid::new_v4()));
    let result = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staged)
        .and_then(|mut file| {
            file.write_all(contents)?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&staged, path));
    if result.is_err() {
        let _ = fs::remove_file(staged);
    }
    result
}

pub(crate) fn is_real_directory(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if metadata.file_attributes() & 0x400 != 0 {
            return false;
        }
    }
    metadata.is_dir()
}

pub(crate) fn weight_matches_sha(
    path: &Path,
    expected: &str,
    execution: JobExecution<'_>,
) -> CoreResult<bool> {
    let mut file = fs::File::open(path)?;
    let mut sha = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        execution.checkpoint()?;
        let length = file.read(&mut buffer)?;
        if length == 0 {
            break;
        }
        sha.update(&buffer[..length]);
    }
    Ok(hex(&sha.finalize()) == expected)
}

pub(crate) fn remove_managed_directories(root: &Path, relative: &[&str]) -> CoreResult<()> {
    let targets = relative
        .iter()
        .map(|path| ((*path).to_owned(), Directory))
        .collect::<Vec<_>>();
    remove_entries(inspect(root, &targets)?)
}

/// The files and directories that exist, or an error if any of the paths leads
/// out of the managed directories.
pub(crate) fn inspect(root: &Path, targets: &[(String, EntryKind)]) -> CoreResult<Vec<LocalEntry>> {
    let root = fs::canonicalize(root)?;
    targets
        .iter()
        .filter_map(|(relative, kind)| inspect_entry(&root, relative, *kind).transpose())
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) enum EntryKind {
    Directory,
    File,
    /// A file that may also be a link to a shared cache.
    Weight,
}

pub(crate) use EntryKind::{Directory, File, Weight};

pub(crate) struct LocalEntry {
    pub path: PathBuf,
    kind: EntryKind,
    pub size: u64,
}

pub(crate) fn non_managed_path() -> CoreError {
    CoreError::OperationUnavailable(
        "Studio can only remove files from the default managed runtime directories, without symlinks in the target path.".into(),
    )
}

fn inspect_entry(root: &Path, relative: &str, kind: EntryKind) -> CoreResult<Option<LocalEntry>> {
    let mut path = root.to_path_buf();
    let mut parts = relative.split('/').peekable();
    while let Some(part) = parts.next() {
        path.push(part);
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let last = parts.peek().is_none();
        if last && matches!(kind, Weight) && metadata.is_symlink() {
            let size = fs::metadata(&path)
                .ok()
                .filter(|target| target.is_file())
                .map_or(0, |target| target.len());
            return Ok(Some(LocalEntry { path, kind, size }));
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const REPARSE_POINT: u32 = 0x400;
            if metadata.file_attributes() & REPARSE_POINT != 0 {
                return Err(non_managed_path());
            }
        }
        let valid = if last && matches!(kind, File | Weight) {
            metadata.file_type().is_file()
        } else {
            metadata.file_type().is_dir()
        };
        if !valid {
            return Err(non_managed_path());
        }
        if last {
            return Ok(Some(LocalEntry {
                path,
                kind,
                size: metadata.len(),
            }));
        }
    }
    Ok(None)
}

pub(crate) fn remove_entries(entries: Vec<LocalEntry>) -> CoreResult<()> {
    for entry in entries {
        match entry.kind {
            Directory => fs::remove_dir_all(entry.path)?,
            File | Weight => fs::remove_file(entry.path)?,
        }
    }
    Ok(())
}
