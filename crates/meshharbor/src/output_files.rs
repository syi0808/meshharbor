//! Writes results to files the caller named, without ever replacing an existing one.
use std::path::PathBuf;

use meshharbor_core::CoreError;

pub(crate) fn canonical_cli_output_path(path: &std::path::Path) -> Result<PathBuf, CoreError> {
    let file_name = path
        .file_name()
        .filter(|name| !name.is_empty())
        .ok_or_else(|| CoreError::InvalidInput("CLI output path must name a file.".into()))?;
    let requested_parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let absolute_parent = if requested_parent.is_absolute() {
        requested_parent.to_path_buf()
    } else {
        std::env::current_dir()?.join(requested_parent)
    };
    let canonical_parent = std::fs::canonicalize(absolute_parent)?;
    if !canonical_parent.is_dir() {
        return Err(CoreError::InvalidInput(
            "CLI output parent must be an existing directory.".into(),
        ));
    }
    Ok(canonical_parent.join(file_name))
}

#[cfg(windows)]
fn cli_output_destinations_alias(
    first: &std::path::Path,
    second: &std::path::Path,
) -> Result<bool, CoreError> {
    use std::os::windows::ffi::OsStrExt;

    let first: Vec<u16> = first.as_os_str().encode_wide().collect();
    let second: Vec<u16> = second.as_os_str().encode_wide().collect();
    let first_len = i32::try_from(first.len()).map_err(|_| {
        CoreError::InvalidInput("CLI output path is too long to compare safely.".into())
    })?;
    let second_len = i32::try_from(second.len()).map_err(|_| {
        CoreError::InvalidInput("CLI output path is too long to compare safely.".into())
    })?;

    // CompareStringOrdinal compares Windows file names without linguistic rules.
    // Its lengths exclude terminating NULs, and 1 requests case-insensitive comparison.
    let result = unsafe {
        windows_sys::Win32::Globalization::CompareStringOrdinal(
            first.as_ptr(),
            first_len,
            second.as_ptr(),
            second_len,
            1,
        )
    };
    match result {
        1 | 3 => Ok(false),
        2 => Ok(true),
        _ => Err(CoreError::Io(std::io::Error::last_os_error())),
    }
}

#[cfg(not(windows))]
fn cli_output_destinations_alias(
    first: &std::path::Path,
    second: &std::path::Path,
) -> Result<bool, CoreError> {
    Ok(first == second)
}

pub(crate) fn preflight_cli_output_paths(
    output_path: Option<&std::path::Path>,
    quad_output_path: Option<&std::path::Path>,
) -> Result<(), CoreError> {
    let output_destination = output_path.map(canonical_cli_output_path).transpose()?;
    let quad_destination = quad_output_path
        .map(canonical_cli_output_path)
        .transpose()?;
    let destinations_alias = match (&output_destination, &quad_destination) {
        (Some(output), Some(quad)) => cli_output_destinations_alias(output, quad)?,
        _ => false,
    };
    if destinations_alias {
        return Err(CoreError::InvalidInput(
            "--output and --quad-output must name different destinations.".into(),
        ));
    }

    for destination in output_destination.iter().chain(quad_destination.iter()) {
        match std::fs::symlink_metadata(destination) {
            Ok(_) => {
                return Err(CoreError::Conflict(format!(
                    "CLI output already exists and was not overwritten: {}",
                    destination.display()
                )));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(CoreError::Io(error)),
        }
    }
    Ok(())
}

pub(crate) fn write_cli_output_with<F>(
    path: &std::path::Path,
    bytes: &[u8],
    write: F,
) -> Result<PathBuf, CoreError>
where
    F: FnOnce(&mut std::fs::File, &std::path::Path, &[u8]) -> std::io::Result<()>,
{
    let destination = canonical_cli_output_path(path)?;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&destination)
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                CoreError::Conflict(format!(
                    "CLI output already exists and was not overwritten: {}",
                    destination.display()
                ))
            } else {
                CoreError::Io(error)
            }
        })?;
    let write_result = write(&mut file, &destination, bytes).and_then(|()| file.sync_all());
    if let Err(error) = write_result {
        drop(file);
        let message = format!(
            "CLI output may be incomplete at {}: {error}",
            destination.display()
        );
        return Err(CoreError::Io(std::io::Error::new(error.kind(), message)));
    }
    Ok(destination)
}

/// Create a CLI output without following or replacing an existing file or symlink.
pub(crate) fn write_cli_output(path: &std::path::Path, bytes: &[u8]) -> Result<PathBuf, CoreError> {
    write_cli_output_with(path, bytes, |file, _, bytes| {
        std::io::Write::write_all(file, bytes)
    })
}

pub(crate) fn canonical_mcp_export_path(
    data_dir: &std::path::Path,
    output_path: &std::path::Path,
) -> Result<PathBuf, CoreError> {
    if !output_path.is_absolute() {
        return Err(CoreError::InvalidInput(
            "Export path must be absolute on the local MCP host.".into(),
        ));
    }
    let configured_export_root = std::env::var_os("MESHHARBOR_EXPORT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir.join("exports"));
    std::fs::create_dir_all(&configured_export_root)?;
    let canonical_export_root = std::fs::canonicalize(&configured_export_root)?;
    let destination = canonical_cli_output_path(output_path)?;
    if !destination
        .parent()
        .is_some_and(|parent| parent.starts_with(&canonical_export_root))
    {
        return Err(CoreError::InvalidInput(format!(
            "MCP exports must stay inside the configured export directory: {}",
            canonical_export_root.display()
        )));
    }
    Ok(destination)
}
