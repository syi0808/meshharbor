use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::watch;
use uuid::Uuid;

use crate::{AssetDescriptor, hash::sha256_hex, inspect_asset, job_execution::AssetJob};

mod artifacts;
mod assets;
mod jobs;
mod library;
mod schema;
#[cfg(test)]
mod tests;

use artifacts::read_bounded_artifact_path;
use assets::MAX_FILENAME_BYTES;
use jobs::job_state_from_transaction;

pub use artifacts::Artifact;
pub use assets::{
    Asset, AssetKind, AssetPage, ModelIdentity, ModelVersion, ModelVersionPage, output_filename,
};
pub use jobs::{Job, JobCommand, JobHistoryPrune, JobState, JobStep};
pub(crate) use library::trashed_model_error;
pub use library::{LibraryAction, LibraryStatus};

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid request: {0}")]
    InvalidInput(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("operation unavailable: {0}")]
    OperationUnavailable(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("job cancelled")]
    Cancelled,
    #[error("local storage error: {0}")]
    Io(#[from] std::io::Error),
    #[error("metadata database error: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("JSON encoding error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("system clock error")]
    Clock,
}

pub type CoreResult<T> = Result<T, CoreError>;

pub struct Store {
    root: PathBuf,
    artifact_root: PathBuf,
    staging_root: PathBuf,
    connection: Mutex<Connection>,
    // A bounded second WAL snapshot for scans, never used for writes or job polling.
    scan_reader: Mutex<Connection>,
    /// Set while a write touches a job record, step or command log.
    jobs_touched: Arc<AtomicBool>,
    job_changes: watch::Sender<()>,
}

/// Exclusive use of the writing connection. Whoever follows the jobs hears about
/// a change once this is released, so they never read the state before it.
struct Writer<'a> {
    connection: Option<MutexGuard<'a, Connection>>,
    store: &'a Store,
}

impl Deref for Writer<'_> {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        self.connection.as_ref().expect("held until dropped")
    }
}

impl DerefMut for Writer<'_> {
    fn deref_mut(&mut self) -> &mut Connection {
        self.connection.as_mut().expect("held until dropped")
    }
}

impl Drop for Writer<'_> {
    fn drop(&mut self) {
        let touched = self.store.jobs_touched.swap(false, Ordering::Relaxed);
        self.connection = None;
        if touched {
            self.store.job_changes.send_replace(());
        }
    }
}

impl Store {
    pub(crate) fn data_root(&self) -> &Path {
        &self.root
    }

    pub fn open(root: impl AsRef<Path>) -> CoreResult<Self> {
        // Workers change their cwd. Resolve relative roots once, without following venv symlinks.
        let root = std::path::absolute(root)?;
        let database = root.join("meshharbor.sqlite3");
        prepare_private_storage(&root, &database)?;
        let mut connection = Connection::open(&database)?;
        connection.pragma_update(None, "foreign_keys", "ON")?;
        connection.pragma_update(None, "journal_mode", "WAL")?;
        schema::migrate(&mut connection)?;
        Self::from_connection(root, connection)
    }

    fn from_connection(root: PathBuf, mut connection: Connection) -> CoreResult<Self> {
        let artifact_root = root.join("artifacts");
        let staging_root = root.join("staging");
        let scan_reader = Connection::open_with_flags(
            root.join("meshharbor.sqlite3"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        // Match Studio's literal toLowerCase().includes() for non-ASCII names.
        use rusqlite::functions::FunctionFlags;
        for conn in [&connection, &scan_reader] {
            conn.create_scalar_function(
                "unicode_lower",
                1,
                FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
                |ctx| Ok(ctx.get_raw(0).as_str()?.to_lowercase()),
            )?;
        }
        let jobs_touched = Arc::new(AtomicBool::new(false));
        let touched = jobs_touched.clone();
        connection.update_hook(Some(move |_, _: &str, table: &str, _| {
            if matches!(table, "jobs" | "job_steps" | "job_commands") {
                touched.store(true, Ordering::Relaxed);
            }
        }))?;
        Ok(Self {
            root,
            artifact_root,
            staging_root,
            connection: Mutex::new(connection),
            scan_reader: Mutex::new(scan_reader),
            jobs_touched,
            job_changes: watch::channel(()).0,
        })
    }

    fn writer(&self) -> Writer<'_> {
        Writer {
            connection: Some(lock(&self.connection)),
            store: self,
        }
    }

    /// Marked as changed after any job, its steps or its command logs change in
    /// this process. Read the records again to learn what happened.
    pub fn job_changes(&self) -> watch::Receiver<()> {
        self.job_changes.subscribe()
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn staging_root(&self) -> &Path {
        &self.staging_root
    }
}

/// Transactions roll back while unwinding, so a panic in one request leaves the
/// connection usable. Do not let it fail every later request as well.
fn lock(connection: &Mutex<Connection>) -> MutexGuard<'_, Connection> {
    connection.lock().unwrap_or_else(PoisonError::into_inner)
}

fn private_directory() -> fs::DirBuilder {
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
}

/// Keep models, prompts and job history private to this OS user. An existing
/// root is left alone because the user may have chosen a shared directory.
fn prepare_private_storage(root: &Path, database: &Path) -> CoreResult<()> {
    let directories = [root.join("artifacts"), root.join("staging")];
    for directory in &directories {
        private_directory().recursive(true).create(directory)?;
    }
    // SQLite gives its WAL files the mode of the database, so set that first.
    let mut options = OpenOptions::new();
    options.create(true).truncate(false).write(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(database)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Libraries from older versions used the umask. Some external drives
        // have no modes; that must not make a library impossible to open.
        for (path, mode) in directories
            .iter()
            .map(|path| (path.as_path(), 0o700))
            .chain([(database, 0o600)])
        {
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
        }
        for suffix in ["-wal", "-shm"] {
            let mut path = database.as_os_str().to_owned();
            path.push(suffix);
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        }
    }
    Ok(())
}

fn timestamp() -> CoreResult<String> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| CoreError::Clock)?
        .as_millis()
        .to_string())
}
