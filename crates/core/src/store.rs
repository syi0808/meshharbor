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

mod library;
mod schema;
pub(crate) use library::trashed_model_error;
pub use library::{LibraryAction, LibraryStatus};

const MAX_STORED_ARTIFACT_BYTES: u64 = crate::MAX_ASSET_BYTES as u64;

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

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AssetKind {
    Image,
    Mesh,
}

impl AssetKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Mesh => "mesh",
        }
    }

    fn from_str(value: &str) -> CoreResult<Self> {
        match value {
            "image" => Ok(Self::Image),
            "mesh" => Ok(Self::Mesh),
            _ => Err(CoreError::InvalidInput(format!(
                "Unknown asset kind '{value}'."
            ))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Artifact {
    pub id: String,
    pub kind: String,
    pub sha256: String,
    pub byte_size: u64,
    pub mime_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Asset {
    pub id: String,
    pub name: String,
    pub kind: AssetKind,
    pub mime_type: String,
    pub sha256: String,
    pub byte_size: u64,
    pub source_asset_id: Option<String>,
    pub metadata: Value,
    pub created_at: String,
    pub artifacts: Vec<Artifact>,
    #[serde(default)]
    pub trashed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelIdentity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_version: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetPage {
    pub items: Vec<Asset>,
    pub next_cursor: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelIdentity {
    pub id: String,
    pub name: String,
    pub generated: bool,
    pub current_asset_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelVersion {
    pub asset_id: String,
    pub number: u64,
    pub parent_number: Option<u64>,
    pub operation: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelVersionPage {
    pub items: Vec<ModelVersion>,
    pub current_asset_id: String,
    pub next_before: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Validating,
    Succeeded,
    Failed,
    Cancelling,
    Cancelled,
}

impl JobState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Validating => "validating",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelling => "cancelling",
            Self::Cancelled => "cancelled",
        }
    }

    fn parse(value: &str) -> CoreResult<Self> {
        match value {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "validating" => Ok(Self::Validating),
            "succeeded" => Ok(Self::Succeeded),
            "failed" => Ok(Self::Failed),
            "cancelling" => Ok(Self::Cancelling),
            "cancelled" => Ok(Self::Cancelled),
            _ => Err(CoreError::InvalidInput(format!(
                "Unknown job state '{value}'."
            ))),
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Job {
    pub id: String,
    pub operation: String,
    pub state: JobState,
    pub input_asset_id: Option<String>,
    #[serde(default)]
    pub input_asset_name: Option<String>,
    pub parameters: Value,
    pub progress: u8,
    pub result: Option<Value>,
    pub error: Option<Value>,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub stage: Option<String>,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct JobStep {
    pub id: i64,
    pub state: JobState,
    pub stage: Option<String>,
    pub at: String,
    pub message: Option<String>,
    pub commands: Vec<JobCommand>,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct JobCommand {
    pub id: i64,
    pub argv: Vec<String>,
    pub cwd: Option<String>,
    pub started_at: String,
    pub ended_at: Option<String>,
    pub outcome: Option<String>,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
}

#[derive(Debug, Clone)]
pub struct ArtifactContent {
    pub artifact: Artifact,
    pub bytes: Vec<u8>,
}

enum SavedName<'a> {
    Exact(String),
    Hosted { name: String, job_id: &'a str },
    Version { suffix: &'a str },
}

#[derive(Default)]
struct SaveExtras<'a> {
    artifacts: &'a [(&'a str, &'a str, &'a [u8])],
    views: Option<&'a crate::PosedGenerationInput>,
    job: Option<AssetJob<'a>>,
}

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

    pub fn import_asset(&self, name: &str, bytes: &[u8]) -> CoreResult<Asset> {
        self.import_with_metadata(name, bytes, None, "source", Value::Null)
    }

    /// Save a file converted from another format. `metadata` tells where it came from.
    pub fn import_converted_asset(
        &self,
        name: &str,
        bytes: &[u8],
        metadata: Value,
    ) -> CoreResult<Asset> {
        self.import_with_metadata(name, bytes, None, "source", metadata)
    }

    pub fn import_derived_asset(
        &self,
        name: &str,
        bytes: &[u8],
        source_asset_id: &str,
        metadata: Value,
    ) -> CoreResult<Asset> {
        self.import_with_metadata(name, bytes, Some(source_asset_id), "derived", metadata)
    }

    pub(crate) fn import_generated_asset(
        &self,
        (name, bytes, descriptor): (&str, &[u8], AssetDescriptor),
        source_asset_id: Option<&str>,
        views: Option<&crate::PosedGenerationInput>,
        mut metadata: Value,
        job: Option<AssetJob<'_>>,
    ) -> CoreResult<Asset> {
        if bytes.is_empty() {
            return Err(CoreError::InvalidInput("Asset file is empty.".into()));
        }
        metadata["origin"] = Value::String("generated".into());
        self.save_asset(
            (
                SavedName::Exact(sanitize_filename(name)?),
                bytes,
                descriptor,
            ),
            source_asset_id,
            "derived",
            metadata,
            SaveExtras {
                views,
                job,
                ..Default::default()
            },
        )
    }

    pub(crate) fn import_hosted_generation(
        &self,
        job_id: &str,
        file: (&str, &[u8], AssetDescriptor),
        source_asset_id: Option<&str>,
        mut metadata: Value,
    ) -> CoreResult<Asset> {
        metadata["origin"] = Value::String("generated".into());
        self.save_asset(
            (
                SavedName::Hosted {
                    name: sanitize_filename(file.0)?,
                    job_id,
                },
                file.1,
                file.2,
            ),
            source_asset_id,
            "derived",
            metadata,
            SaveExtras::default(),
        )
    }

    /// Import a derived asset and its secondary artifacts in the same database transaction.
    /// This prevents an output preview from being visible when its primary editable artifact
    /// (for example, the original QuadriFlow OBJ) could not be committed.
    pub fn import_derived_asset_with_artifacts(
        &self,
        name: &str,
        bytes: &[u8],
        source_asset_id: &str,
        metadata: Value,
        additional_artifacts: &[(&str, &str, &[u8])],
    ) -> CoreResult<Asset> {
        self.import_with_metadata_and_artifacts(
            name,
            bytes,
            Some(source_asset_id),
            "derived",
            metadata,
            additional_artifacts,
        )
    }

    fn import_with_metadata(
        &self,
        name: &str,
        bytes: &[u8],
        source_asset_id: Option<&str>,
        artifact_kind: &str,
        extra_metadata: Value,
    ) -> CoreResult<Asset> {
        self.import_with_metadata_and_artifacts(
            name,
            bytes,
            source_asset_id,
            artifact_kind,
            extra_metadata,
            &[],
        )
    }

    fn import_with_metadata_and_artifacts(
        &self,
        name: &str,
        bytes: &[u8],
        source_asset_id: Option<&str>,
        artifact_kind: &str,
        extra_metadata: Value,
        additional_artifacts: &[(&str, &str, &[u8])],
    ) -> CoreResult<Asset> {
        if bytes.is_empty() {
            return Err(CoreError::InvalidInput("Asset file is empty.".into()));
        }
        let descriptor = inspect_asset(name, bytes)?;
        self.save_asset(
            (
                SavedName::Exact(sanitize_filename(name)?),
                bytes,
                descriptor,
            ),
            source_asset_id,
            artifact_kind,
            extra_metadata,
            SaveExtras {
                artifacts: additional_artifacts,
                ..Default::default()
            },
        )
    }

    pub(crate) fn save_mesh_version(
        &self,
        source: &Asset,
        suffix: &str,
        bytes: &[u8],
        metadata: Value,
        artifacts: &[(&str, &str, &[u8])],
        job: Option<AssetJob<'_>>,
    ) -> CoreResult<Asset> {
        let descriptor = inspect_asset("result.glb", bytes)?;
        self.save_asset(
            (SavedName::Version { suffix }, bytes, descriptor),
            Some(&source.id),
            "derived",
            metadata,
            SaveExtras {
                artifacts,
                job,
                ..Default::default()
            },
        )
    }

    fn save_asset(
        &self,
        (name, bytes, descriptor): (SavedName<'_>, &[u8], AssetDescriptor),
        source_asset_id: Option<&str>,
        artifact_kind: &str,
        extra_metadata: Value,
        SaveExtras {
            artifacts: additional_artifacts,
            views,
            job,
        }: SaveExtras<'_>,
    ) -> CoreResult<Asset> {
        let mut metadata = descriptor.metadata;
        if let (Some(base), Some(extra)) = (metadata.as_object_mut(), extra_metadata.as_object()) {
            for (key, value) in extra {
                base.insert(key.clone(), value.clone());
            }
        }
        // Stage large writes outside the SQLite lock, but don't expose any new
        // content-addressed file until the library transaction accepts this version.
        let primary = self.stage(bytes)?;
        let mut additional = Vec::with_capacity(additional_artifacts.len());
        for (kind, mime_type, extra_bytes) in additional_artifacts {
            if kind.trim().is_empty() || mime_type.trim().is_empty() || extra_bytes.is_empty() {
                return Err(CoreError::InvalidInput(
                    "Secondary artifacts require nonempty kind, MIME type, and bytes.".into(),
                ));
            }
            additional.push((*kind, *mime_type, self.stage(extra_bytes)?));
        }

        let asset_id = format!("asset_{}", Uuid::new_v4().simple());
        let created_at = timestamp()?;
        let metadata_json = serde_json::to_string(&metadata)?;
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let model_id = if descriptor.kind == AssetKind::Mesh {
            let source_model_id = match source_asset_id {
                Some(source_id) => transaction
                    .query_row(
                        "SELECT model_id FROM assets WHERE id=?1",
                        [source_id],
                        |row| row.get::<_, Option<String>>(0),
                    )
                    .optional()?
                    .flatten(),
                None => None,
            };
            Some(source_model_id.unwrap_or_else(|| asset_id.clone()))
        } else {
            None
        };
        if let Some(id) = model_id.as_deref().filter(|id| *id != asset_id) {
            library::require_active_model(&transaction, id)?;
        }
        let model_version = match model_id.as_deref() {
            Some(id) if id == asset_id => Some(1),
            Some(id) => Some(transaction.query_row(
                "SELECT COALESCE(MAX(model_version),0)+1 FROM assets WHERE model_id=?1",
                [id],
                |row| row.get::<_, i64>(0),
            )?),
            None => None,
        };
        let safe_name = match name {
            SavedName::Exact(value) => value,
            SavedName::Hosted { name, job_id } => {
                let (Some(provider), Some(task)) = (
                    metadata["provider"].as_str(),
                    metadata["cloud_task_id"].as_str(),
                ) else {
                    return Err(CoreError::InvalidInput(
                        "Missing hosted result identity.".into(),
                    ));
                };
                // Serialize duplicate recoveries across engines. Commit the model ID
                // with its bytes so a crash before the job finishes is recoverable.
                let existing = cloud_asset_id(&transaction, provider, task)?;
                let saved_id = existing.as_ref().unwrap_or(&asset_id);
                let changed = transaction.execute(
                    "UPDATE jobs SET parameters_json=json_set(parameters_json,'$.cloud_asset_id',?1),updated_at=?2
                    WHERE id=?3 AND state='running' AND json_extract(parameters_json,'$.cloud_task_id')=?4",
                    params![saved_id,created_at,job_id,task])?;
                if changed != 1 {
                    return Err(CoreError::Cancelled);
                }
                if let Some(existing) = existing {
                    let saved = Self::read_asset(&transaction, &existing)?
                        .ok_or_else(|| CoreError::NotFound("Missing cloud model.".into()))?;
                    transaction.commit()?;
                    return Ok(saved);
                }
                name
            }
            SavedName::Version { suffix } => {
                let version = model_version
                    .ok_or_else(|| CoreError::InvalidInput("Expected a mesh version.".into()))?;
                // Keep familiar first-edit names; subsequent edits and branches use
                // the actual version number assigned under the write transaction.
                let label = if version > 2 {
                    format!("v{version}-{suffix}")
                } else {
                    suffix.into()
                };
                // A library label can contain dots, and is not a filename.
                // Derive from the original import even after a display rename.
                let root: String = transaction.query_row(
                    "SELECT name FROM assets WHERE id=?1",
                    [&model_id],
                    |row| row.get(0),
                )?;
                output_filename(&root, &label, "glb")?
            }
        };
        transaction.execute(
            "INSERT INTO assets (id,name,kind,mime_type,sha256,byte_size,source_asset_id,metadata_json,created_at,model_id,model_version)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
            params![
                asset_id,
                safe_name,
                descriptor.kind.as_str(),
                descriptor.mime_type,
                primary.sha256,
                bytes.len() as i64,
                source_asset_id,
                metadata_json,
                created_at,
                model_id,
                model_version,
            ],
        )?;
        let primary = (artifact_kind, descriptor.mime_type, primary);
        let files: Vec<_> = std::iter::once(primary).chain(additional).collect();
        for (kind, mime_type, file) in &files {
            self.insert_artifact(&transaction, &asset_id, kind, mime_type, file, &created_at)?;
        }
        if let Some(views) = views {
            for view in &views.references {
                transaction.execute(
                    "INSERT INTO model_views(model_id,image_id) VALUES (?1,?2)",
                    params![asset_id, view.asset_id],
                )?;
            }
        }
        if let Some(model_id) = model_id {
            if model_id == asset_id {
                transaction.execute(
                    "INSERT INTO model_heads (model_id,current_asset_id) VALUES (?1,?1)",
                    [&asset_id],
                )?;
            } else {
                transaction.execute(
                    "UPDATE model_heads SET current_asset_id=?1 WHERE model_id=?2 AND current_asset_id=?3",
                    params![asset_id, model_id, source_asset_id],
                )?;
            }
        }
        if let Some(AssetJob { id, mut result }) = job {
            result["asset_id"] = Value::String(asset_id.clone());
            // Do this before publication: a rejected transition must not leave
            // a new file, model version, head pointer or successful job behind.
            let changed = transaction.execute(
                "UPDATE jobs SET state='succeeded',progress=100,result_json=?2,error_json=NULL,updated_at=?3
                 WHERE id=?1 AND state='validating'",
                params![id, serde_json::to_string(&result)?, timestamp()?],
            )?;
            if changed != 1 {
                return Err(CoreError::Conflict(
                    "Asset job is no longer committing.".into(),
                ));
            }
        }
        for (_, _, file) in files {
            file.publish()?;
        }
        transaction.commit()?;
        drop(conn);
        self.get_asset(&asset_id)?.ok_or_else(|| {
            CoreError::Conflict("Imported asset was not visible after commit.".into())
        })
    }

    pub fn cloud_asset(&self, provider: &str, task: &str) -> CoreResult<Option<Asset>> {
        let conn = self.writer();
        match cloud_asset_id(&conn, provider, task)? {
            Some(id) => Self::read_asset(&conn, &id),
            None => Ok(None),
        }
    }

    pub fn attach_cloud_export(
        &self,
        job: &str,
        asset_id: &str,
        mime: &str,
        bytes: &[u8],
    ) -> CoreResult<()> {
        let staged = self.stage(bytes)?;
        let mut conn = self.writer();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if job_state_from_transaction(&tx, job)? != JobState::Running {
            return Err(CoreError::Cancelled);
        }
        let asset = Self::read_asset(&tx, asset_id)?
            .ok_or_else(|| CoreError::NotFound("The original model is missing.".into()))?;
        if !asset.artifacts.iter().any(|a| a.kind == "cloud_export") {
            self.insert_artifact(&tx, asset_id, "cloud_export", mime, &staged, &timestamp()?)?;
            tx.execute("UPDATE assets SET metadata_json=json_set(metadata_json,'$.cloud_conversion_task_id',
                (SELECT json_extract(parameters_json,'$.cloud_conversion_task_id') FROM jobs WHERE id=?2)) WHERE id=?1",params![asset_id,job])?;
            staged.publish()?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn add_artifact(
        &self,
        asset_id: &str,
        kind: &str,
        mime_type: &str,
        bytes: &[u8],
    ) -> CoreResult<Artifact> {
        if self.get_asset(asset_id)?.is_none() {
            return Err(CoreError::NotFound(format!(
                "Asset '{asset_id}' was not found."
            )));
        }
        let staged = self.stage(bytes)?;
        let sha256 = staged.sha256.clone();
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let created_at = timestamp()?;
        let id = self.insert_artifact(
            &transaction,
            asset_id,
            kind,
            mime_type,
            &staged,
            &created_at,
        )?;
        staged.publish()?;
        transaction.commit()?;
        Ok(Artifact {
            id,
            kind: kind.to_string(),
            sha256,
            byte_size: bytes.len() as u64,
            mime_type: mime_type.to_string(),
        })
    }

    fn insert_artifact(
        &self,
        transaction: &Transaction<'_>,
        asset_id: &str,
        kind: &str,
        mime_type: &str,
        file: &StagedArtifact<'_>,
        created_at: &str,
    ) -> CoreResult<String> {
        let id = format!("artifact_{}", Uuid::new_v4().simple());
        let storage_path = file
            .destination
            .strip_prefix(&self.root)
            .expect("artifact below store")
            .to_string_lossy();
        transaction.execute(
            "INSERT INTO artifacts (id,asset_id,kind,sha256,byte_size,mime_type,storage_path,created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![
                id,
                asset_id,
                kind,
                file.sha256,
                file.bytes.len() as i64,
                mime_type,
                storage_path,
                created_at
            ],
        )?;
        Ok(id)
    }

    pub fn get_asset(&self, id: &str) -> CoreResult<Option<Asset>> {
        let conn = self.writer();
        Self::read_asset(&conn, id)
    }

    fn read_asset(conn: &Connection, id: &str) -> CoreResult<Option<Asset>> {
        Ok(Self::read_assets(conn, &[id])?.pop())
    }

    /// Load one bounded page in request order, with the primary artifact first.
    /// The JSON array carries the page order as well as the IDs, so we can
    /// reuse a single prepared statement for every page size and direct lookup.
    fn read_assets(conn: &Connection, ids: &[&str]) -> CoreResult<Vec<Asset>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut statement = conn.prepare_cached(
            "SELECT version.id,version.name,version.kind,version.mime_type,version.sha256,version.byte_size,
                    version.source_asset_id,version.metadata_json,version.created_at,
                    root.id,COALESCE(item.label,root.name),
                    root.source_asset_id IS NOT NULL OR json_extract(root.metadata_json,'$.origin') IS 'generated',
                    head.current_asset_id,version.model_version,COALESCE(item.trashed,0),
                    f.id,f.kind,f.sha256,f.byte_size,f.mime_type
             FROM json_each(?1) AS requested
             JOIN assets AS version ON version.id=requested.value
             LEFT JOIN assets AS root ON root.id=version.model_id
             LEFT JOIN library_items AS item ON item.root_id=COALESCE(version.model_id,version.id)
             LEFT JOIN model_heads AS head ON head.model_id=root.id
             LEFT JOIN artifacts AS f ON f.asset_id=version.id
             ORDER BY requested.key, (f.sha256=version.sha256) DESC, f.created_at, f.id",
        )?;
        let mut rows = statement.query([serde_json::to_string(ids)?])?;
        let mut assets = Vec::<Asset>::with_capacity(ids.len());
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            if assets.last().is_none_or(|previous| previous.id != id) {
                let model = match (row.get(9)?, row.get(10)?, row.get(12)?) {
                    (Some(id), Some(name), Some(current_asset_id)) => Some(ModelIdentity {
                        id,
                        name,
                        generated: row.get(11)?,
                        current_asset_id,
                    }),
                    _ => None,
                };
                assets.push(Asset {
                    id,
                    name: row.get(1)?,
                    kind: AssetKind::from_str(&row.get::<_, String>(2)?)?,
                    mime_type: row.get(3)?,
                    sha256: row.get(4)?,
                    byte_size: row.get::<_, i64>(5)? as u64,
                    source_asset_id: row.get(6)?,
                    metadata: serde_json::from_str(&row.get::<_, String>(7)?)?,
                    created_at: row.get(8)?,
                    artifacts: Vec::new(),
                    trashed: row.get(14)?,
                    model_version: row.get::<_, Option<i64>>(13)?.map(|n| n as u64),
                    model,
                });
            }
            if let Some(id) = row.get(15)? {
                assets
                    .last_mut()
                    .expect("current asset")
                    .artifacts
                    .push(Artifact {
                        id,
                        kind: row.get(16)?,
                        sha256: row.get(17)?,
                        byte_size: row.get::<_, i64>(18)? as u64,
                        mime_type: row.get(19)?,
                    });
            }
        }
        Ok(assets)
    }

    pub fn list_assets(&self, limit: usize) -> CoreResult<Vec<Asset>> {
        let conn = self.writer();
        let transaction = conn.unchecked_transaction()?;
        let ids = {
            let mut statement =
                transaction.prepare("SELECT id FROM assets WHERE COALESCE(model_id,id) NOT IN (SELECT root_id FROM library_items WHERE trashed=1) ORDER BY created_at DESC,id LIMIT ?1")?;
            let rows =
                statement.query_map([limit.clamp(1, 200) as i64], |row| row.get::<_, String>(0))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        let ids = ids.iter().map(String::as_str).collect::<Vec<_>>();
        let items = Self::read_assets(&transaction, &ids)?;
        transaction.commit()?;
        Ok(items)
    }

    /// Read one stable page of assets ordered newest first. Cursor pagination keeps older
    /// assets reachable without loading the entire workspace into the dashboard.
    pub fn list_assets_page(
        &self,
        limit: usize,
        cursor: Option<&str>,
        query: Option<&str>,
        kind: Option<AssetKind>,
        derived: Option<bool>,
    ) -> CoreResult<AssetPage> {
        self.read_asset_page(limit, cursor, query, kind, derived, false)
    }

    pub fn list_models_page(
        &self,
        limit: usize,
        cursor: Option<&str>,
        query: Option<&str>,
        generated: Option<bool>,
    ) -> CoreResult<AssetPage> {
        self.read_asset_page(limit, cursor, query, Some(AssetKind::Mesh), generated, true)
    }

    fn read_asset_page(
        &self,
        limit: usize,
        cursor: Option<&str>,
        query: Option<&str>,
        kind: Option<AssetKind>,
        derived: Option<bool>,
        models_only: bool,
    ) -> CoreResult<AssetPage> {
        const MAX_PAGE_SIZE: usize = 100;
        const MAX_SEARCH_BYTES: usize = 256;

        let page_size = limit.clamp(1, MAX_PAGE_SIZE);
        let query = query.map(str::trim).filter(|value| !value.is_empty());
        if query.is_some_and(|value| value.len() > MAX_SEARCH_BYTES) {
            return Err(CoreError::InvalidInput(format!(
                "Asset search query exceeds {MAX_SEARCH_BYTES} bytes."
            )));
        }
        let search_pattern = query.map(str::to_lowercase);

        let reader = if search_pattern.is_some() || derived.is_some() {
            &self.scan_reader
        } else {
            &self.connection
        };
        let conn = lock(reader);
        let transaction = conn.unchecked_transaction()?;
        let asset_ids = {
            let cursor_created_at = match cursor {
                Some(cursor) => Some(
                    transaction
                        .query_row(
                            "SELECT created_at FROM assets WHERE id=?1 AND (NOT ?2 OR id=model_id)",
                            params![cursor, models_only],
                            |row| row.get::<_, String>(0),
                        )
                        .optional()?
                        .ok_or_else(|| {
                            CoreError::InvalidInput("Asset page cursor is unknown.".into())
                        })?,
                ),
                None => None,
            };
            // The optional-cursor OR forces a scan from the start of assets_page_idx.
            // Seek to the timestamp, then break ties in ascending ID order.
            let range = if cursor.is_some() {
                "AND created_at <= ?4 AND (created_at < ?4 OR id > ?5)"
            } else {
                ""
            };
            let mut statement = transaction.prepare_cached(&format!(
                "SELECT id, COALESCE(model_heads.current_asset_id, id) FROM assets
                 LEFT JOIN model_heads ON ?7 AND model_heads.model_id=assets.id
                 LEFT JOIN library_items AS item ON item.root_id=COALESCE(assets.model_id,assets.id)
                 WHERE COALESCE(item.trashed,0)=0
                   AND (?1 IS NULL OR instr(unicode_lower(CASE WHEN ?7 THEN COALESCE(item.label,name) ELSE name END), ?1)>0)
                   AND (?2 IS NULL OR kind = ?2)
                   AND (NOT ?7 OR assets.model_id=assets.id)
                   AND (?3 IS NULL OR ?3 = (
                        source_asset_id IS NOT NULL OR json_extract(metadata_json,'$.origin') IS 'generated'))
                   {range}
                 ORDER BY created_at DESC, id ASC
                 LIMIT ?6"
            ))?;
            let rows = statement.query_map(
                params![
                    search_pattern,
                    kind.map(AssetKind::as_str),
                    derived.map(|value| if value { 1_i64 } else { 0_i64 }),
                    cursor_created_at,
                    cursor,
                    (page_size + 1) as i64,
                    models_only,
                ],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
            )?;
            rows.collect::<Result<Vec<_>, _>>()?
        };

        let has_more = asset_ids.len() > page_size;
        let page_ids = &asset_ids[..asset_ids.len().min(page_size)];
        let next_cursor = has_more
            .then(|| page_ids.last().map(|(root, _)| root.clone()))
            .flatten();
        let ids = page_ids
            .iter()
            .map(|(_, id)| id.as_str())
            .collect::<Vec<_>>();
        let items = Self::read_assets(&transaction, &ids)?;
        transaction.commit()?;
        Ok(AssetPage { items, next_cursor })
    }

    pub fn list_model_versions(
        &self,
        model_id: &str,
        limit: usize,
        before: Option<u64>,
    ) -> CoreResult<ModelVersionPage> {
        let page_size = limit.clamp(1, 100);
        let conn = self.writer();
        let transaction = conn.unchecked_transaction()?;
        let current_asset_id = transaction
            .query_row(
                "SELECT current_asset_id FROM model_heads WHERE model_id=?1",
                [model_id],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| CoreError::NotFound("Model was not found.".into()))?;
        let mut items = {
            let mut statement = transaction.prepare(
                "SELECT version.id,version.model_version,parent.model_version,
                        json_extract(version.metadata_json,'$.operation'),version.created_at
                 FROM assets AS version LEFT JOIN assets AS parent ON parent.id=version.source_asset_id AND parent.model_id=?1
                 WHERE version.model_id=?1 AND (?2 IS NULL OR version.model_version < ?2)
                 ORDER BY version.model_version DESC LIMIT ?3",
            )?;
            let rows = statement.query_map(
                params![
                    model_id,
                    before.map(|value| value.min(i64::MAX as u64) as i64),
                    (page_size + 1) as i64
                ],
                |row| {
                    Ok(ModelVersion {
                        asset_id: row.get(0)?,
                        number: row.get::<_, i64>(1)? as u64,
                        parent_number: row.get::<_, Option<i64>>(2)?.map(|number| number as u64),
                        operation: row.get(3)?,
                        created_at: row.get(4)?,
                    })
                },
            )?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        transaction.commit()?;
        let has_more = items.len() > page_size;
        items.truncate(page_size);
        let next_before = has_more
            .then(|| items.last().map(|item| item.number))
            .flatten();
        Ok(ModelVersionPage {
            items,
            current_asset_id,
            next_before,
        })
    }

    pub fn restore_model_version(&self, model_id: &str, asset_id: &str) -> CoreResult<Asset> {
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        library::require_active_model(&transaction, model_id)?;
        let written = transaction.execute(
            "UPDATE model_heads SET current_asset_id=?2 WHERE model_id=?1
             AND EXISTS (SELECT 1 FROM assets WHERE model_id=?1 AND id=?2)",
            params![model_id, asset_id],
        )?;
        if written == 0 {
            return Err(CoreError::NotFound(
                "That version does not belong to this model.".into(),
            ));
        }
        let asset = Self::read_asset(&transaction, asset_id)?
            .ok_or_else(|| CoreError::NotFound("Model version was not found.".into()))?;
        transaction.commit()?;
        Ok(asset)
    }

    /// List persisted job records, newest update first. This does not resume or modify jobs.
    pub fn list_jobs(&self, limit: usize) -> CoreResult<Vec<Job>> {
        self.query_jobs(
            "ORDER BY j.updated_at DESC, j.id DESC LIMIT ?1",
            [limit.clamp(1, 200) as i64],
        )
    }

    pub fn list_dashboard_jobs(&self, limit: usize, before: Option<&str>) -> CoreResult<Vec<Job>> {
        let limit = limit.clamp(1, 200) as i64;
        if let Some(before) = before {
            return self.query_jobs(
                "WHERE j.state IN ('succeeded','failed','cancelled')
                 AND (j.updated_at, j.id) < (SELECT updated_at, id FROM jobs WHERE id=?2
                    AND state IN ('succeeded','failed','cancelled'))
                 ORDER BY j.updated_at DESC, j.id DESC LIMIT ?1",
                params![limit, before],
            );
        }
        // Bound the terminal page independently of the active queue. Both sets
        // and their input names come from the same SQLite statement/snapshot.
        self.query_jobs(
            "WHERE j.id IN (
                SELECT id FROM jobs WHERE state NOT IN ('succeeded','failed','cancelled')
                UNION ALL SELECT id FROM (
                    SELECT id FROM jobs WHERE state IN ('succeeded','failed','cancelled')
                    ORDER BY updated_at DESC, id DESC LIMIT ?1
                )
             )
             ORDER BY j.state IN ('succeeded','failed','cancelled'), j.updated_at DESC, j.id DESC",
            [limit],
        )
    }

    pub fn list_runtime_jobs(&self, backend: &str) -> CoreResult<Vec<Job>> {
        self.query_jobs(
            "WHERE j.operation GLOB 'runtime.*' AND json_extract(j.parameters_json, '$.backend_id') = ?1
             ORDER BY j.updated_at DESC, j.id DESC LIMIT 6",
            [backend],
        )
    }

    pub fn get_job(&self, id: &str) -> CoreResult<Option<Job>> {
        Ok(self.query_jobs("WHERE j.id=?1", [id])?.pop())
    }

    fn query_jobs(
        &self,
        clause: &'static str,
        params: impl rusqlite::Params,
    ) -> CoreResult<Vec<Job>> {
        let conn = self.writer();
        let mut statement = conn.prepare_cached(&format!(
            "SELECT j.id,j.operation,j.state,j.input_asset_id,j.parameters_json,j.progress,
                    j.result_json,j.error_json,j.created_at,j.updated_at,j.started_at,j.stage,a.name
             FROM jobs AS j LEFT JOIN assets AS a ON a.id=j.input_asset_id {clause}"
        ))?;
        let mut rows = statement.query(params)?;
        let mut jobs = Vec::new();
        while let Some(row) = rows.next()? {
            let json = |index: usize| -> CoreResult<Option<Value>> {
                Ok(row
                    .get::<_, Option<String>>(index)?
                    .map(|value| serde_json::from_str(&value))
                    .transpose()?)
            };
            jobs.push(Job {
                id: row.get(0)?,
                operation: row.get(1)?,
                state: JobState::parse(&row.get::<_, String>(2)?)?,
                input_asset_id: row.get(3)?,
                parameters: serde_json::from_str(&row.get::<_, String>(4)?)?,
                progress: row.get(5)?,
                result: json(6)?,
                error: json(7)?,
                created_at: row.get(8)?,
                updated_at: row.get(9)?,
                started_at: row.get(10)?,
                stage: row.get(11)?,
                input_asset_name: row.get(12)?,
            });
        }
        Ok(jobs)
    }

    pub fn get_artifact(&self, artifact_id: &str) -> CoreResult<Artifact> {
        self.writer()
            .query_row(
                "SELECT id,kind,sha256,byte_size,mime_type FROM artifacts WHERE id=?1",
                [artifact_id],
                |row| {
                    Ok(Artifact {
                        id: row.get(0)?,
                        kind: row.get(1)?,
                        sha256: row.get(2)?,
                        byte_size: row.get::<_, i64>(3)? as u64,
                        mime_type: row.get(4)?,
                    })
                },
            )
            .optional()?
            .ok_or_else(|| CoreError::NotFound(format!("Artifact '{artifact_id}' was not found.")))
    }

    pub fn read_artifact(&self, artifact_id: &str) -> CoreResult<ArtifactContent> {
        let artifact = self.get_artifact(artifact_id)?;
        let bytes = self.read_artifact_bytes(&artifact)?;
        Ok(ArtifactContent { artifact, bytes })
    }

    /// Read a recorded file and check its size and SHA-256.
    pub fn read_artifact_bytes(&self, artifact: &Artifact) -> CoreResult<Vec<u8>> {
        read_verified_artifact(&self.stored_path(&artifact.sha256)?, artifact)
    }

    pub fn artifact_path(&self, artifact_id: &str) -> CoreResult<PathBuf> {
        let conn = self.writer();
        let hash = conn
            .query_row(
                "SELECT sha256 FROM artifacts WHERE id=?1",
                [artifact_id],
                |row| row.get::<_, String>(0),
            )
            .optional()?
            .ok_or_else(|| {
                CoreError::NotFound(format!("Artifact '{artifact_id}' was not found."))
            })?;
        self.stored_path(&hash)
    }

    /// A missing file may be downloaded again. A damaged file must never be
    /// treated as missing or silently replaced, even when its length matches.
    pub fn verify_stored_artifact(&self, artifact: &Artifact) -> CoreResult<bool> {
        let Some(path) = self.existing_artifact_path(&artifact.sha256)? else {
            return Ok(false);
        };
        read_verified_artifact(&path, artifact)?;
        Ok(true)
    }

    pub fn restore_missing_artifact(&self, artifact: &Artifact, bytes: &[u8]) -> CoreResult<()> {
        if artifact.byte_size != bytes.len() as u64 {
            return Err(CoreError::Conflict(
                "Downloaded file does not match the stored size.".into(),
            ));
        }
        if self.verify_stored_artifact(artifact)? {
            return Ok(());
        }
        self.restore_content(&artifact.sha256, bytes)
    }

    // A missing file is already gone. Never follow a symlink, including a
    // dangling link, or treat permission failures as missing files.
    fn existing_artifact_path(&self, hash: &str) -> CoreResult<Option<PathBuf>> {
        let path = self.stored_path(hash)?;
        for (entry, file) in [
            (self.artifact_root.as_path(), false),
            (path.parent().expect("hash parent"), false),
            (&path, true),
        ] {
            let metadata = match fs::symlink_metadata(entry) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                result => result?,
            };
            if (file && !metadata.is_file()) || (!file && !metadata.is_dir()) {
                return Err(CoreError::Conflict(
                    "Expected a regular stored artifact.".into(),
                ));
            }
        }
        Ok(Some(path))
    }

    // Legacy storage_path values may be absolute or relative to a different
    // working directory. Only the content key is portable across restores.
    fn stored_path(&self, hash: &str) -> CoreResult<PathBuf> {
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err(CoreError::Conflict(
                "Invalid stored artifact SHA-256.".into(),
            ));
        }
        Ok(self.artifact_path_for_hash(hash))
    }

    pub fn create_job(
        &self,
        operation: &str,
        input_asset_id: Option<&str>,
        parameters: &Value,
    ) -> CoreResult<Job> {
        self.create_owned_job(operation, input_asset_id, parameters, false, None)
    }

    pub fn create_running_job(
        &self,
        operation: &str,
        input_asset_id: Option<&str>,
        parameters: &Value,
    ) -> CoreResult<Job> {
        self.create_owned_job(operation, input_asset_id, parameters, true, None)
    }

    pub fn create_owned_job(
        &self,
        operation: &str,
        input_asset_id: Option<&str>,
        parameters: &Value,
        running: bool,
        owner: Option<&str>,
    ) -> CoreResult<Job> {
        let id = format!("job_{}", Uuid::new_v4().simple());
        let now = timestamp()?;
        let parameters_json = serde_json::to_string(parameters)?;
        let state = if running {
            JobState::Running
        } else {
            JobState::Queued
        };
        let conn = self.writer();
        conn.execute(
            "INSERT INTO jobs (id,operation,state,input_asset_id,parameters_json,progress,created_at,updated_at,started_at,service_owner)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?7,?8,?9)",
            params![id, operation, state.as_str(), input_asset_id, parameters_json,
                if running { 5 } else { 0 }, now, running.then_some(&now), owner],
        )?;
        drop(conn);
        self.get_job(&id)?
            .ok_or_else(|| CoreError::Conflict("Created job was not visible after commit.".into()))
    }

    pub fn update_job(
        &self,
        id: &str,
        next_state: JobState,
        progress: u8,
        result: Option<Value>,
        error: Option<Value>,
    ) -> CoreResult<Job> {
        if progress > 100 {
            return Err(CoreError::InvalidInput(
                "Job progress must be in the range 0 to 100.".into(),
            ));
        }
        let now = timestamp()?;
        let result_json = result.as_ref().map(serde_json::to_string).transpose()?;
        let error_json = error.as_ref().map(serde_json::to_string).transpose()?;
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = job_state_from_transaction(&transaction, id)?;
        if !valid_transition(&current, &next_state) {
            return Err(CoreError::Conflict(format!(
                "Job state cannot transition from '{}' to '{}'.",
                current.as_str(),
                next_state.as_str()
            )));
        }
        transaction.execute(
            "UPDATE jobs SET state=?2,progress=?3,result_json=COALESCE(?4,result_json),error_json=COALESCE(?5,error_json),updated_at=?6,
             started_at=CASE WHEN ?2='running' AND started_at IS NULL THEN ?6 ELSE started_at END WHERE id=?1",
            params![id, next_state.as_str(), progress, result_json, error_json, now],
        )?;
        transaction.commit()?;
        drop(conn);
        self.get_job(id)?
            .ok_or_else(|| CoreError::NotFound(format!("Job '{id}' was not found.")))
    }

    pub fn update_running_job_stage(&self, id: &str, stage: &str) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            "UPDATE jobs SET stage=?2,updated_at=?3 WHERE id=?1 AND state='running' AND stage IS NOT ?2",
            params![id, stage, timestamp()?],
        )?;
        Ok(())
    }

    /// Save the provider's task identifier even if cancellation followed the paid submission.
    pub fn record_cloud_generation_task(&self, id: &str, task_id: &str) -> CoreResult<()> {
        self.record_cloud_task(id, task_id, "$.cloud_task_id")
    }

    pub fn record_cloud_conversion_task(&self, id: &str, task_id: &str) -> CoreResult<()> {
        self.record_cloud_task(id, task_id, "$.cloud_conversion_task_id")
    }

    fn record_cloud_task(&self, id: &str, task_id: &str, field: &str) -> CoreResult<()> {
        let conn = self.writer();
        let updated = conn.execute(
            "UPDATE jobs SET parameters_json=json_set(parameters_json, ?4, ?2),updated_at=?3
             WHERE id=?1 AND operation='model.generate' AND state IN ('running','cancelling')
                 AND json_extract(parameters_json, ?4) IS NULL",
            params![id, task_id, timestamp()?, field],
        )?;
        if updated != 1 {
            return Err(CoreError::Conflict(
                "Cannot record a second or inactive cloud task.".into(),
            ));
        }
        Ok(())
    }

    pub fn finish_job(&self, id: &str, result: CoreResult<Value>) -> CoreResult<()> {
        let now = timestamp()?;
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = job_state_from_transaction(&transaction, id)?;
        if current.is_terminal() {
            return Ok(());
        }
        let (next, value, error) = match result {
            _ if current == JobState::Cancelling => (JobState::Cancelled, None, None),
            Err(CoreError::Cancelled) => (JobState::Cancelled, None, None),
            Err(error) => (
                JobState::Failed,
                None,
                Some(serde_json::json!({"message":error.to_string()})),
            ),
            Ok(value) => {
                if current != JobState::Validating {
                    transaction.execute(
                        "UPDATE jobs SET state='validating',progress=90,updated_at=?2 WHERE id=?1",
                        params![id, now],
                    )?;
                }
                (JobState::Succeeded, Some(value), None)
            }
        };
        transaction.execute(
            "UPDATE jobs SET state=?2,progress=100,result_json=?3,error_json=?4,updated_at=?5 WHERE id=?1",
            params![id, next.as_str(), value.map(|value| value.to_string()), error.map(|error| error.to_string()), now],
        )?;
        transaction.commit()?;
        Ok(())
    }

    pub(crate) fn note_job_step(&self, job_id: &str, message: &str) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            "UPDATE job_steps SET message=?2 WHERE id=(SELECT id FROM job_steps WHERE job_id=?1 ORDER BY id DESC LIMIT 1)",
            params![job_id, message],
        )?;
        Ok(())
    }

    pub(crate) fn begin_job_command(
        &self,
        job_id: &str,
        argv: &[String],
        cwd: Option<&str>,
    ) -> CoreResult<i64> {
        let conn = self.writer();
        conn.execute(
            "INSERT INTO job_commands(step_id,argv_json,cwd,started_at)
             VALUES ((SELECT id FROM job_steps WHERE job_id=?1 ORDER BY id DESC LIMIT 1),?2,?3,?4)",
            params![job_id, serde_json::to_string(argv)?, cwd, timestamp()?],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub(crate) fn update_job_command_log(
        &self,
        id: i64,
        stderr: bool,
        tail: &str,
        truncated: bool,
    ) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            if stderr {
                "UPDATE job_commands SET stderr=?2,truncated=truncated OR ?3 WHERE id=?1"
            } else {
                "UPDATE job_commands SET stdout=?2,truncated=truncated OR ?3 WHERE id=?1"
            },
            params![id, tail, truncated],
        )?;
        Ok(())
    }

    pub(crate) fn end_job_command(&self, id: i64, outcome: &str) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            "UPDATE job_commands SET ended_at=?2,outcome=?3 WHERE id=?1",
            params![id, timestamp()?, outcome],
        )?;
        Ok(())
    }

    pub fn job_steps(&self, job_id: &str) -> CoreResult<Vec<JobStep>> {
        let conn = self.writer();
        if !conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM jobs WHERE id=?1)",
            [job_id],
            |row| row.get::<_, bool>(0),
        )? {
            return Err(CoreError::NotFound(format!(
                "Job '{job_id}' was not found."
            )));
        }
        let mut steps = conn.prepare(
            "SELECT id,state,stage,at,message FROM job_steps WHERE job_id=?1 ORDER BY id",
        )?;
        let mut commands = conn.prepare("SELECT id,argv_json,cwd,started_at,ended_at,outcome,stdout,stderr,truncated FROM job_commands WHERE step_id=?1 ORDER BY id")?;
        let mut rows = steps.query([job_id])?;
        let mut history = Vec::new();
        while let Some(row) = rows.next()? {
            let step_id = row.get::<_, i64>(0)?;
            let mut command_rows = commands.query([step_id])?;
            let mut entries = Vec::new();
            while let Some(command) = command_rows.next()? {
                entries.push(JobCommand {
                    id: command.get(0)?,
                    argv: serde_json::from_str(&command.get::<_, String>(1)?)?,
                    cwd: command.get(2)?,
                    started_at: command.get(3)?,
                    ended_at: command.get(4)?,
                    outcome: command.get(5)?,
                    stdout: command.get(6)?,
                    stderr: command.get(7)?,
                    truncated: command.get(8)?,
                });
            }
            history.push(JobStep {
                id: step_id,
                state: JobState::parse(&row.get::<_, String>(1)?)?,
                stage: row.get(2)?,
                at: row.get(3)?,
                message: row.get(4)?,
                commands: entries,
            });
        }
        Ok(history)
    }

    pub fn job_cancellation_requested(&self, id: &str) -> CoreResult<bool> {
        let conn = self.writer();
        Ok(conn.query_row(
            "SELECT state IN ('cancelling','cancelled') FROM jobs WHERE id=?1",
            [id],
            |row| row.get(0),
        )?)
    }

    pub fn cancel_job(&self, id: &str) -> CoreResult<Job> {
        self.request_job_cancellation(id, false)
    }

    pub fn request_job_cancellation(&self, id: &str, queued_only: bool) -> CoreResult<Job> {
        let conn = self.writer();
        conn.execute(
            "UPDATE jobs SET state=CASE state WHEN 'queued' THEN 'cancelled' ELSE 'cancelling' END,
                progress=CASE state WHEN 'queued' THEN 100 ELSE progress END,updated_at=?2
             WHERE id=?1 AND (state='queued' OR (NOT ?3 AND state='running'))",
            params![id, timestamp()?, queued_only],
        )?;
        drop(conn);
        let job = self
            .get_job(id)?
            .ok_or_else(|| CoreError::NotFound(format!("Job '{id}' was not found.")))?;
        match job.state {
            JobState::Cancelled => Ok(job),
            JobState::Cancelling if !queued_only => Ok(job),
            JobState::Succeeded | JobState::Failed => Err(CoreError::Conflict(
                "A completed job cannot be cancelled.".into(),
            )),
            _ if queued_only => Err(CoreError::Conflict(
                "The job is no longer waiting in the queue.".into(),
            )),
            _ => Err(CoreError::Conflict(
                "This job cannot be stopped safely at its current stage.".into(),
            )),
        }
    }

    /// Mark persisted nonterminal jobs as failed after an unclean exit.
    ///
    /// The caller must ensure that no other MeshHarbor process is using this
    /// store. This deliberately does not resume work or delete partial assets.
    pub fn recover_interrupted_jobs(&self) -> CoreResult<Vec<Job>> {
        self.recover_jobs(None)
    }

    pub fn recover_service_jobs(&self, owner: Option<&str>) -> CoreResult<Vec<Job>> {
        self.recover_jobs(Some(owner))
    }

    pub fn active_job_owners(&self) -> CoreResult<Vec<String>> {
        let conn = self.writer();
        let mut statement = conn.prepare(
            "SELECT DISTINCT service_owner FROM jobs WHERE service_owner IS NOT NULL
             AND state IN ('queued','running','validating','cancelling')",
        )?;
        Ok(statement
            .query_map([], |row| row.get(0))?
            .collect::<Result<_, _>>()?)
    }

    pub fn stop_service_jobs(&self, owner: &str) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            "UPDATE jobs SET state=CASE state WHEN 'queued' THEN 'cancelled' ELSE 'cancelling' END,
                progress=CASE state WHEN 'queued' THEN 100 ELSE progress END,updated_at=?2
             WHERE service_owner=?1 AND state IN ('queued','running')",
            params![owner, timestamp()?],
        )?;
        Ok(())
    }

    fn recover_jobs(&self, scope: Option<Option<&str>>) -> CoreResult<Vec<Job>> {
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let unfinished_jobs = {
            let mut statement = transaction.prepare(
                "SELECT id, state FROM jobs
                 WHERE state IN ('queued','running','validating','cancelling')
                 AND (NOT ?1 OR service_owner IS ?2)
                 ORDER BY created_at ASC, rowid ASC",
            )?;
            let rows = statement.query_map(params![scope.is_some(), scope.flatten()], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            rows.collect::<Result<Vec<_>, _>>()?
        };

        let now = timestamp()?;
        for (id, state) in &unfinished_jobs {
            let error = serde_json::json!({
                "code": "interrupted",
                "message": "This job was unfinished when MeshHarbor last exited. It was not resumed; inspect existing assets before retrying.",
                "previous_state": state,
            });
            transaction.execute(
                "UPDATE jobs SET state='failed',progress=100,error_json=?2,updated_at=?3 WHERE id=?1",
                params![id, error.to_string(), now],
            )?;
            transaction.execute(
                "UPDATE job_commands SET ended_at=?2,outcome='Interrupted'
                 WHERE ended_at IS NULL AND step_id IN (SELECT id FROM job_steps WHERE job_id=?1)",
                params![id, now],
            )?;
        }
        transaction.commit()?;
        drop(conn);
        unfinished_jobs
            .into_iter()
            .map(|(id, _)| {
                self.get_job(&id)?
                    .ok_or_else(|| CoreError::NotFound(format!("Job '{id}' was not found.")))
            })
            .collect()
    }

    fn artifact_path_for_hash(&self, hash: &str) -> PathBuf {
        self.artifact_root.join(&hash[..2]).join(hash)
    }

    /// Write bytes that must hash to an already recorded content key. Never
    /// overwrites a concurrent writer.
    fn restore_content(&self, sha256: &str, bytes: &[u8]) -> CoreResult<()> {
        let staged = self.stage(bytes)?;
        if staged.sha256 != sha256 {
            return Err(CoreError::InvalidInput(
                "The file content does not match its recorded SHA-256.".into(),
            ));
        }
        staged.publish()
    }

    /// Hash the payload once and write it next to its content-addressed path.
    fn stage<'a>(&self, bytes: &'a [u8]) -> CoreResult<StagedArtifact<'a>> {
        let sha256 = sha256_hex(bytes);
        StagedArtifact::prepare(self.artifact_path_for_hash(&sha256), sha256, bytes)
    }
}

struct StagedArtifact<'a> {
    temporary: Option<PathBuf>,
    destination: PathBuf,
    bytes: &'a [u8],
    sha256: String,
}

impl Drop for StagedArtifact<'_> {
    fn drop(&mut self) {
        if let Some(path) = self.temporary.take() {
            let _ = fs::remove_file(path);
        }
    }
}

impl<'a> StagedArtifact<'a> {
    fn prepare(destination: PathBuf, sha256: String, bytes: &'a [u8]) -> CoreResult<Self> {
        if bytes.len() as u64 > MAX_STORED_ARTIFACT_BYTES {
            return Err(CoreError::InvalidInput(format!(
                "Artifact exceeds the {} MiB storage limit.",
                MAX_STORED_ARTIFACT_BYTES / (1024 * 1024)
            )));
        }

        let mut staged = Self {
            temporary: None,
            destination,
            bytes,
            sha256,
        };
        if staged.destination.exists() {
            let verified = staged.verify_existing();
            // Unless it was just deleted with the rest of Trash.
            if staged.destination.exists() {
                verified?;
                return Ok(staged);
            }
        }
        staged.write_temporary()?;
        Ok(staged)
    }

    fn verify_existing(&self) -> CoreResult<()> {
        verify_existing_content_addressed(&self.destination, self.bytes, &self.sha256)
    }

    fn write_temporary(&mut self) -> CoreResult<()> {
        let parent = self
            .destination
            .parent()
            .expect("artifact has parent directory");
        fs::create_dir_all(parent)?;
        let temporary = parent.join(format!(".tmp-{}", Uuid::new_v4().simple()));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        self.temporary = Some(temporary);
        file.write_all(self.bytes)?;
        file.sync_all()?;
        Ok(())
    }

    /// Call this in the write transaction that records the file. Emptying Trash
    /// deletes files in such a transaction, so it cannot do so before the commit.
    fn publish(mut self) -> CoreResult<()> {
        if self.temporary.is_none() && !self.destination.exists() {
            self.write_temporary()?;
        }
        let Some(temporary) = &self.temporary else {
            return Ok(());
        };
        match fs::hard_link(temporary, &self.destination) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                self.verify_existing()
            }
            Err(error) => Err(error.into()),
        }
    }
}

fn read_bounded_artifact_path(
    path: &Path,
    expected_size: u64,
    description: &str,
) -> CoreResult<Vec<u8>> {
    if expected_size > MAX_STORED_ARTIFACT_BYTES {
        return Err(CoreError::Conflict(format!(
            "{description} has a recorded size above the {} MiB artifact limit.",
            MAX_STORED_ARTIFACT_BYTES / (1024 * 1024)
        )));
    }

    let metadata = fs::symlink_metadata(path).map_err(|error| {
        CoreError::Conflict(format!("{description} could not be verified: {error}"))
    })?;
    if !metadata.file_type().is_file() {
        return Err(CoreError::Conflict(format!(
            "{description} is not a regular artifact file."
        )));
    }
    if metadata.len() != expected_size {
        return Err(CoreError::Conflict(format!(
            "{description} has {} bytes; the recorded size is {expected_size}.",
            metadata.len()
        )));
    }

    let read_limit = expected_size.checked_add(1).ok_or_else(|| {
        CoreError::Conflict(format!("{description} has an invalid recorded size."))
    })?;
    let file = fs::File::open(path).map_err(|error| {
        CoreError::Conflict(format!("{description} could not be verified: {error}"))
    })?;
    let mut bounded = file.take(read_limit);
    let mut bytes = Vec::new();
    bounded.read_to_end(&mut bytes).map_err(|error| {
        CoreError::Conflict(format!("{description} could not be verified: {error}"))
    })?;
    if bytes.len() as u64 != expected_size {
        return Err(CoreError::Conflict(format!(
            "{description} changed size while being read."
        )));
    }
    Ok(bytes)
}

fn read_verified_artifact(path: &Path, artifact: &Artifact) -> CoreResult<Vec<u8>> {
    let description = format!("Artifact '{}'", artifact.id);
    let bytes = read_bounded_artifact_path(path, artifact.byte_size, &description)?;
    if sha256_hex(&bytes) != artifact.sha256 {
        return Err(CoreError::Conflict(format!(
            "{description} failed SHA-256 verification; stored data may be corrupt."
        )));
    }
    Ok(bytes)
}

fn verify_existing_content_addressed(
    path: &Path,
    expected_bytes: &[u8],
    expected_sha256: &str,
) -> CoreResult<()> {
    let description = format!("Content-addressed artifact '{expected_sha256}'");
    let existing = read_bounded_artifact_path(path, expected_bytes.len() as u64, &description)?;
    if existing != expected_bytes {
        return Err(CoreError::Conflict(format!(
            "{description} does not match the expected content; existing data was left untouched."
        )));
    }
    Ok(())
}

fn cloud_asset_id(conn: &Connection, provider: &str, task: &str) -> CoreResult<Option<String>> {
    Ok(conn.query_row(
        "SELECT id FROM assets WHERE id=model_id AND json_extract(metadata_json,'$.provider')=?1
        AND json_extract(metadata_json,'$.cloud_task_id')=?2 LIMIT 1",
        params![provider, task], |row| row.get(0)).optional()?)
}

fn job_state_from_transaction(transaction: &Transaction<'_>, id: &str) -> CoreResult<JobState> {
    let state = transaction
        .query_row("SELECT state FROM jobs WHERE id=?1", [id], |row| {
            row.get::<_, String>(0)
        })
        .optional()?
        .ok_or_else(|| CoreError::NotFound(format!("Job '{id}' was not found.")))?;
    JobState::parse(&state)
}

fn valid_transition(current: &JobState, next: &JobState) -> bool {
    matches!(
        (current, next),
        (
            JobState::Queued,
            JobState::Running | JobState::Cancelled | JobState::Failed
        ) | (
            JobState::Running,
            JobState::Validating | JobState::Failed | JobState::Cancelling | JobState::Cancelled
        ) | (
            JobState::Validating,
            JobState::Succeeded | JobState::Failed | JobState::Cancelling | JobState::Cancelled
        ) | (JobState::Cancelling, JobState::Cancelled | JobState::Failed)
    )
}

fn timestamp() -> CoreResult<String> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| CoreError::Clock)?
        .as_millis()
        .to_string())
}

const MAX_FILENAME_BYTES: usize = 240;

/// Reserve the suffix and extension first, then truncate only the UTF-8 stem.
pub fn output_filename(name: &str, suffix: &str, extension: &str) -> CoreResult<String> {
    let stem = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let tail = format!("-{suffix}.{extension}");
    let mut end = stem
        .len()
        .min(MAX_FILENAME_BYTES.saturating_sub(tail.len()));
    while !stem.is_char_boundary(end) {
        end -= 1;
    }
    sanitize_filename(&format!("{}{tail}", &stem[..end]))
}

fn sanitize_filename(name: &str) -> CoreResult<String> {
    let base = Path::new(name)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    let cleaned = base
        .chars()
        .filter(|character| !character.is_control() && *character != '/' && *character != '\\')
        .collect::<String>()
        .trim()
        .to_string();
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." || cleaned.len() > MAX_FILENAME_BYTES
    {
        return Err(CoreError::InvalidInput(
            "Asset filename is empty or unsafe.".into(),
        ));
    }
    Ok(cleaned)
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        sync::atomic::{AtomicU64, Ordering},
    };

    use serde_json::json;

    use super::*;

    static NEXT: AtomicU64 = AtomicU64::new(0);

    pub(super) fn temp_dir() -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("meshharbor-core-{}-{n}", std::process::id()))
    }

    #[test]
    fn a_panic_while_holding_the_connection_does_not_break_later_requests() {
        let root = temp_dir();
        let store = Store::open(&root).unwrap();
        let panicked = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let mut connection = super::lock(&store.connection);
                    let transaction = connection.transaction().unwrap();
                    transaction
                        .execute("INSERT INTO pending_artifact_deletions VALUES ('x')", [])
                        .unwrap();
                    panic!("request failed while writing");
                })
                .join()
        });
        assert!(panicked.is_err() && store.connection.is_poisoned());
        assert!(store.list_assets(10).unwrap().is_empty());
        let pending: u32 = super::lock(&store.connection)
            .query_row("SELECT count(*) FROM pending_artifact_deletions", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(pending, 0, "the interrupted write must be rolled back");
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn library_files_are_private_including_those_from_older_versions() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        let root = temp_dir();
        let database = root.join("meshharbor.sqlite3");
        drop(Store::open(&root).unwrap());
        assert_eq!(mode(&root), 0o700);

        for (path, old) in [
            (root.clone(), 0o755),
            (root.join("artifacts"), 0o755),
            (root.join("staging"), 0o755),
            (database.clone(), 0o644),
        ] {
            fs::set_permissions(path, fs::Permissions::from_mode(old)).unwrap();
        }
        let store = Store::open(&root).unwrap();
        store
            .import_asset("tiny.png", &crate::glb::test_png_with_dimensions(1, 1))
            .unwrap();
        assert_eq!(mode(&root.join("artifacts")), 0o700);
        assert_eq!(mode(&root.join("staging")), 0o700);
        assert_eq!(mode(&database), 0o600);
        assert_eq!(mode(&root.join("meshharbor.sqlite3-wal")), 0o600);
        assert_eq!(mode(&root), 0o755, "an existing root keeps its mode");
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_library_from_a_newer_version_is_refused_unchanged() {
        let root = temp_dir();
        let store = Store::open(&root).unwrap();
        super::lock(&store.connection)
            .pragma_update(None, "user_version", 9_999)
            .unwrap();
        drop(store);
        let Err(CoreError::Conflict(message)) = Store::open(&root) else {
            panic!("a newer library must be refused");
        };
        assert!(message.contains("newer version of MeshHarbor"), "{message}");
        let version: i64 = Connection::open(root.join("meshharbor.sqlite3"))
            .unwrap()
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(version, 9_999);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn names_reserve_suffix_and_extension_at_utf8_boundaries() {
        for name in ["a".repeat(236), "가".repeat(78), "😀".repeat(59)] {
            let output = output_filename(&format!("{name}.png"), "generated", "fbx").unwrap();
            assert!(output.len() <= MAX_FILENAME_BYTES);
            assert!(name.starts_with(output.strip_suffix("-generated.fbx").unwrap()));
        }
        assert_eq!(
            output_filename("part.one.jpg", "generated", "glb").unwrap(),
            "part.one-generated.glb"
        );
    }

    #[test]
    fn repeated_edits_name_the_actual_version_without_accumulating_suffixes() {
        let dir = temp_dir();
        let core = crate::OperationCore::open(&dir).unwrap();
        let bytes = crate::glb::encode_position_only_glb(
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[0, 1, 2],
        )
        .unwrap();
        let name = format!("{}.glb", "한".repeat(78));
        let first = core.import_asset(&name, &bytes).unwrap();
        let mut current = first.clone();
        for version in 2..=31 {
            current = core
                .process_mesh_asset(
                    &current.id,
                    crate::MeshOperation::OptimizeRendering,
                    json!({}),
                )
                .unwrap()
                .asset;
            assert!(current.name.len() <= MAX_FILENAME_BYTES);
            assert_eq!(current.model_version, Some(version));
            assert_eq!(current.name.matches("-render-optimized").count(), 1);
            if version > 2 {
                assert!(
                    current
                        .name
                        .ends_with(&format!("-v{version}-render-optimized.glb"))
                );
            }
        }
        assert_eq!(
            core.store().get_asset(&first.id).unwrap().unwrap().name,
            name
        );
        drop(core);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn moved_store_uses_content_keys_for_legacy_primary_and_secondary_files() {
        let dir = temp_dir();
        let moved = temp_dir();
        let store = Store::open(&dir).unwrap();
        let bytes = crate::glb::test_png_with_dimensions(1, 1);
        let asset = store.import_asset("first.png", &bytes).unwrap();
        let extra = store
            .add_artifact(&asset.id, "other", "text/plain", b"extra")
            .unwrap();
        let id = &asset.artifacts[0].id;
        let old = store.artifact_path(id).unwrap();
        store.connection.lock().unwrap().execute(
            "UPDATE artifacts SET storage_path=CASE WHEN id=?1 THEN ?2 ELSE 'old/relative/file' END",
            params![id,old.to_str().unwrap()]).unwrap();
        drop(store);
        fs::rename(&dir, &moved).unwrap();
        let store = Store::open(&moved).unwrap();
        assert!(store.artifact_path(id).unwrap().starts_with(&moved));
        assert_eq!(store.read_artifact(id).unwrap().bytes, bytes);
        assert_eq!(store.read_artifact(&extra.id).unwrap().bytes, b"extra");
        store
            .connection
            .lock()
            .unwrap()
            .execute("UPDATE artifacts SET sha256='.'", [])
            .unwrap();
        assert!(store.artifact_path(id).is_err());
        assert!(store.read_artifact(id).is_err());
        drop(store);
        fs::remove_dir_all(moved).unwrap();
    }

    #[test]
    fn imports_immutable_content_addressed_asset_and_lists_it() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let bytes = crate::glb::test_png_with_dimensions(1, 1);
        let imported = store.import_asset("../draft.png", &bytes).unwrap();
        assert_eq!(imported.name, "draft.png");
        assert_eq!(imported.kind, AssetKind::Image);
        assert_eq!(imported.artifacts.len(), 1);
        assert_eq!(
            store
                .read_artifact(&imported.artifacts[0].id)
                .unwrap()
                .bytes,
            bytes
        );
        assert_eq!(store.list_assets(10).unwrap().len(), 1);
        assert_eq!(
            store.get_asset(&imported.id).unwrap().unwrap().sha256,
            imported.sha256
        );
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cancelled_or_duplicate_cloud_exports_do_not_publish_unused_files() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let mesh = crate::glb::encode_position_only_glb(
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[0, 1, 2],
        )
        .unwrap();
        let asset = store.import_asset("mesh.glb", &mesh).unwrap();
        let job = store
            .create_running_job("model.generate", None, &json!({}))
            .unwrap();
        let attach = |bytes| store.attach_cloud_export(&job.id, &asset.id, "model/obj", bytes);
        attach(b"wanted").unwrap();
        attach(b"duplicate").unwrap();
        store.request_job_cancellation(&job.id, false).unwrap();
        assert!(matches!(attach(b"cancelled"), Err(CoreError::Cancelled)));
        assert!(
            store
                .artifact_path_for_hash(&sha256_hex(b"wanted"))
                .exists()
        );
        assert!(
            !store
                .artifact_path_for_hash(&sha256_hex(b"duplicate"))
                .exists()
        );
        assert!(
            !store
                .artifact_path_for_hash(&sha256_hex(b"cancelled"))
                .exists()
        );
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn asset_and_job_outcomes_survive_restart_as_a_unit() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let mesh = crate::glb::encode_position_only_glb(
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[0, 1, 2],
        )
        .unwrap();
        let job = store
            .create_running_job("model.generate", None, &json!({}))
            .unwrap();
        let execution = crate::job_execution::JobExecution::for_job(&store, &job.id);
        let save = |job| {
            store.import_generated_asset(
                (
                    "generated.glb",
                    &mesh,
                    inspect_asset("generated.glb", &mesh).unwrap(),
                ),
                None,
                None,
                json!({}),
                Some(job),
            )
        };
        store
            .connection
            .lock()
            .unwrap()
            .execute_batch(
                "CREATE TEMP TRIGGER fail_finalization BEFORE UPDATE OF state ON jobs
             WHEN NEW.state='succeeded' BEGIN SELECT RAISE(ABORT,'write error'); END;",
            )
            .unwrap();
        assert!(save(execution.begin_asset_commit(json!({})).unwrap().unwrap()).is_err());
        assert!(store.list_assets(10).unwrap().is_empty());
        assert!(!store.artifact_path_for_hash(&sha256_hex(&mesh)).exists());
        store
            .connection
            .lock()
            .unwrap()
            .execute_batch("DROP TRIGGER fail_finalization")
            .unwrap();
        store
            .finish_job(&job.id, Err(CoreError::Conflict("write error".into())))
            .unwrap();

        let retry = store
            .create_running_job("model.generate", None, &json!({}))
            .unwrap();
        let execution = crate::job_execution::JobExecution::for_job(&store, &retry.id);
        let asset = save(
            execution
                .begin_asset_commit(json!({"seed":42}))
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        // No separate finish_job() call before reopening the database.
        drop(store);
        let store = Store::open(&dir).unwrap();
        assert!(store.recover_interrupted_jobs().unwrap().is_empty());
        let saved = store.get_job(&retry.id).unwrap().unwrap();
        assert_eq!(saved.state, JobState::Succeeded);
        assert_eq!(saved.result, Some(json!({"seed":42,"asset_id":asset.id})));
        assert_eq!(store.list_assets(10).unwrap().len(), 1);
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn generated_models_without_source_assets_have_their_own_lineage_and_filter() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let document = br#"{"asset":{"version":"2.0"}} "#;
        let mut bytes = b"glTF".to_vec();
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&((20 + document.len()) as u32).to_le_bytes());
        bytes.extend_from_slice(&(document.len() as u32).to_le_bytes());
        bytes.extend_from_slice(b"JSON");
        bytes.extend_from_slice(document);

        let imported = store.import_asset("imported.glb", &bytes).unwrap();
        let generated = store
            .import_generated_asset(
                (
                    "generated.glb",
                    &bytes,
                    inspect_asset("generated.glb", &bytes).unwrap(),
                ),
                None,
                None,
                json!({"input_mode": "text"}),
                None,
            )
            .unwrap();
        assert!(generated.source_asset_id.is_none());
        assert!(generated.model.as_ref().unwrap().generated);
        assert_eq!(generated.model_version, Some(1));
        assert_eq!(generated.artifacts[0].kind, "derived");
        let edited = store
            .import_derived_asset("edited.glb", &bytes, &generated.id, json!({}))
            .unwrap();
        assert_eq!(edited.model.as_ref().unwrap().id, generated.id);
        assert!(edited.model.as_ref().unwrap().generated);
        assert_eq!(edited.model_version, Some(2));
        for (generated_only, expected) in [(true, &edited.id), (false, &imported.id)] {
            let page = store
                .list_models_page(10, None, None, Some(generated_only))
                .unwrap();
            assert_eq!(page.items.len(), 1);
            assert_eq!(&page.items[0].id, expected);
        }
        let job = store
            .create_job("model.generate", None, &json!({"input_mode":"text"}))
            .unwrap();
        store
            .update_job(&job.id, JobState::Running, 5, None, None)
            .unwrap();
        assert_eq!(
            store.cancel_job(&job.id).unwrap().state,
            JobState::Cancelling
        );
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn migrates_legacy_model_lineage_without_merging_image_based_generations() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        {
            let conn = store.connection.lock().unwrap();
            conn.execute_batch(
                "DROP TABLE library_items;
                 DROP TABLE model_heads;
                 DROP INDEX assets_cloud_task_idx;
                 DROP INDEX assets_model_idx;
                 DROP INDEX assets_source_idx;
                 ALTER TABLE assets DROP COLUMN model_version;
                 ALTER TABLE assets DROP COLUMN model_id;",
            )
            .unwrap();
            for (id, kind, parent) in [
                ("reference", "image", None),
                ("generated", "mesh", Some("reference")),
                ("cleanup", "mesh", Some("generated")),
                ("retopology", "mesh", Some("cleanup")),
                ("separate-model", "mesh", Some("reference")),
            ] {
                conn.execute(
                    "INSERT INTO assets (id,name,kind,mime_type,sha256,byte_size,source_asset_id,metadata_json,created_at)
                     VALUES (?1,?1,?2,'model/gltf-binary','fixture',0,?3,'{}','1000')",
                    params![id, kind, parent],
                ).unwrap();
            }
        }
        drop(store);
        let store = Store::open(&dir).unwrap();
        let page = store.list_models_page(10, None, None, Some(true)).unwrap();
        assert_eq!(
            page.items
                .iter()
                .map(|asset| asset.id.as_str())
                .collect::<Vec<_>>(),
            ["retopology", "separate-model"]
        );
        assert_eq!(page.items[0].model.as_ref().unwrap().id, "generated");
        let history = store.list_model_versions("generated", 2, None).unwrap();
        assert_eq!(history.current_asset_id, "retopology");
        assert_eq!(history.items[0].number, 3);
        assert_eq!(history.items[0].parent_number, Some(2));
        assert_eq!(history.next_before, Some(2));
        let older = store
            .list_model_versions("generated", 2, history.next_before)
            .unwrap();
        assert_eq!(older.items[0].asset_id, "generated");
        assert_eq!(older.items[0].number, 1);
        assert!(older.next_before.is_none());
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn batched_pages_preserve_order_versions_and_all_artifacts() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let png = crate::glb::test_png_with_dimensions(2, 2);
        let image = store.import_asset("image.png", &png).unwrap();
        let mesh = crate::glb::encode_position_only_glb(
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[0, 1, 2],
        )
        .unwrap();
        let original = store.import_asset("panel.glb", &mesh).unwrap();
        let edited = store
            .save_mesh_version(
                &original,
                "cleaned",
                &mesh,
                json!({}),
                &[("preview", "image/png", &png)],
                None,
            )
            .unwrap();
        let next = store.import_asset("next.glb", &mesh).unwrap();
        // Force tied timestamps, including the two artifacts of the edited model.
        store
            .connection
            .lock()
            .unwrap()
            .execute_batch("UPDATE assets SET created_at='1'; UPDATE artifacts SET created_at='1';")
            .unwrap();
        let models = store.list_models_page(50, None, None, None).unwrap();
        assert_eq!(models.items.len(), 2);
        let root_ids = models
            .items
            .iter()
            .map(|asset| asset.model.as_ref().unwrap().id.as_str())
            .collect::<Vec<_>>();
        assert!(root_ids.is_sorted());
        assert!(root_ids.contains(&original.id.as_str()) && root_ids.contains(&next.id.as_str()));
        let first = store
            .list_models_page(1, None, Some(".glb"), Some(false))
            .unwrap();
        assert_eq!(first.next_cursor.as_deref(), Some(root_ids[0]));
        // The cursor is the root, not its current version, even when hidden
        // between requests and another model shares its timestamp.
        store.organize(root_ids[0], LibraryAction::Trash).unwrap();
        let second = store
            .list_models_page(1, first.next_cursor.as_deref(), Some(".glb"), Some(false))
            .unwrap();
        assert_eq!(second.items[0].id, models.items[1].id);
        assert!(second.next_cursor.is_none());
        store.organize(root_ids[0], LibraryAction::Restore).unwrap();
        let version = models
            .items
            .iter()
            .find(|item| item.id == edited.id)
            .unwrap();
        assert_eq!(version.model_version, Some(2));
        assert_eq!(version.artifacts.len(), 2);
        assert_eq!(version.artifacts[0].sha256, edited.sha256);
        assert_eq!(version.artifacts[1].sha256, image.sha256);
        let all = store.list_assets(200).unwrap();
        assert_eq!(all.len(), 4);
        assert!(all.iter().map(|item| &item.id).is_sorted());
        assert_eq!(
            all.iter().map(|item| item.artifacts.len()).sum::<usize>(),
            5
        );
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn asset_pages_use_a_stable_cursor_without_duplicates_or_gaps() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let bytes = crate::glb::test_png_with_dimensions(1, 1);
        for name in [
            "first.png",
            "second.png",
            "third.png",
            "fourth.png",
            "fifth.png",
        ] {
            store.import_asset(name, &bytes).unwrap();
        }

        let expected: Vec<_> = store
            .list_assets(200)
            .unwrap()
            .into_iter()
            .map(|asset| asset.id)
            .collect();
        let mut actual = Vec::new();
        let mut cursor = None;
        loop {
            let page = store
                .list_assets_page(2, cursor.as_deref(), None, None, None)
                .unwrap();
            assert!(page.items.len() <= 2);
            actual.extend(page.items.into_iter().map(|asset| asset.id));
            match page.next_cursor {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        assert_eq!(actual, expected);
        assert!(
            store
                .list_assets_page(2, Some("missing-asset-cursor"), None, None, None)
                .is_err()
        );
        let empty = store
            .list_assets_page(2, None, Some("no-such-asset"), None, None)
            .unwrap();
        assert!(empty.items.is_empty());
        assert_eq!(empty.next_cursor, None);

        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn model_search_lowercases_unicode_and_treats_wildcards_literally() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let mesh = crate::glb::encode_position_only_glb(
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[0, 1, 2],
        )
        .unwrap();
        let asset = store.import_asset("school.glb", &mesh).unwrap();
        store
            .organize(
                &asset.id,
                LibraryAction::Rename {
                    name: "École_학교".into(),
                },
            )
            .unwrap();
        for query in ["ÉCOLE", "école", "e_학", "학교"] {
            assert_eq!(
                store
                    .list_models_page(10, None, Some(query), None)
                    .unwrap()
                    .items
                    .len(),
                1
            );
        }
        for query in ["ecole", "école%", "é_ole"] {
            assert!(
                store
                    .list_models_page(10, None, Some(query), None)
                    .unwrap()
                    .items
                    .is_empty()
            );
        }
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn asset_pages_filter_names_literally_by_kind_and_origin() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let bytes = crate::glb::test_png_with_dimensions(1, 1);
        let source = store.import_asset("Oak%Panel Source.png", &bytes).unwrap();
        let exact_derived = store
            .import_derived_asset("Oak%Panel Derived.png", &bytes, &source.id, json!({}))
            .unwrap();
        store
            .import_derived_asset("OakZZPanel Derived.png", &bytes, &source.id, json!({}))
            .unwrap();

        let exact = store
            .list_assets_page(
                20,
                None,
                Some("oak%panel"),
                Some(AssetKind::Image),
                Some(true),
            )
            .unwrap();
        assert_eq!(
            exact
                .items
                .iter()
                .map(|asset| asset.id.as_str())
                .collect::<Vec<_>>(),
            vec![exact_derived.id.as_str()]
        );

        let originals = store
            .list_assets_page(
                20,
                None,
                Some("oak%panel"),
                Some(AssetKind::Image),
                Some(false),
            )
            .unwrap();
        assert_eq!(
            originals
                .items
                .iter()
                .map(|asset| asset.id.as_str())
                .collect::<Vec<_>>(),
            vec![source.id.as_str()]
        );
        let wrong_kind = store
            .list_assets_page(20, None, Some("oak%panel"), Some(AssetKind::Mesh), None)
            .unwrap();
        assert!(wrong_kind.items.is_empty());

        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn duplicate_import_reuses_valid_content_addressed_artifact() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let bytes = crate::glb::test_png_with_dimensions(1, 1);
        let first = store.import_asset("first.png", &bytes).unwrap();
        let second = store.import_asset("second.png", &bytes).unwrap();

        assert_ne!(first.id, second.id);
        assert_eq!(first.sha256, second.sha256);
        assert_eq!(
            store.artifact_path(&first.artifacts[0].id).unwrap(),
            store.artifact_path(&second.artifacts[0].id).unwrap()
        );
        assert_eq!(
            store.read_artifact(&second.artifacts[0].id).unwrap().bytes,
            bytes
        );

        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn restoring_a_missing_artifact_requires_the_original_content() {
        let root = temp_dir();
        let store = Store::open(&root).unwrap();
        let mut bytes = crate::glb::test_png_with_dimensions(1, 1);
        let asset = store.import_asset("image.png", &bytes).unwrap();
        let file = &asset.artifacts[0];
        let path = store.artifact_path(&file.id).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(!store.verify_stored_artifact(file).unwrap());
        assert!(store.restore_missing_artifact(file, &bytes[1..]).is_err());
        bytes[0] ^= 1;
        assert!(store.restore_missing_artifact(file, &bytes).is_err());
        assert!(!path.exists());
        bytes[0] ^= 1;
        store.restore_missing_artifact(file, &bytes).unwrap();
        assert!(store.verify_stored_artifact(file).unwrap());
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn read_artifact_rejects_same_length_sha256_mismatch_without_repairing() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let bytes = crate::glb::test_png_with_dimensions(1, 1);
        let asset = store.import_asset("source.png", &bytes).unwrap();
        let artifact = &asset.artifacts[0];
        let path = store.artifact_path(&artifact.id).unwrap();
        let mut corrupted = bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 1;
        fs::write(&path, &corrupted).unwrap();

        let error = store.read_artifact(&artifact.id).unwrap_err();
        assert!(error.to_string().contains("SHA-256 verification"));
        assert_eq!(fs::read(&path).unwrap(), corrupted);

        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn read_artifact_rejects_truncated_and_oversized_files() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let bytes = crate::glb::test_png_with_dimensions(1, 1);
        let asset = store.import_asset("source.png", &bytes).unwrap();
        let artifact = &asset.artifacts[0];
        let path = store.artifact_path(&artifact.id).unwrap();

        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(
            store
                .read_artifact(&artifact.id)
                .unwrap_err()
                .to_string()
                .contains("recorded size")
        );

        let mut oversized = bytes.clone();
        oversized.push(0);
        fs::write(&path, &oversized).unwrap();
        assert!(
            store
                .read_artifact(&artifact.id)
                .unwrap_err()
                .to_string()
                .contains("recorded size")
        );

        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn read_artifact_rejects_untrusted_oversized_database_metadata() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let bytes = crate::glb::test_png_with_dimensions(1, 1);
        let asset = store.import_asset("source.png", &bytes).unwrap();
        let artifact = &asset.artifacts[0];
        {
            let connection = store.connection.lock().unwrap();
            connection
                .execute(
                    "UPDATE artifacts SET byte_size=?1 WHERE id=?2",
                    rusqlite::params![MAX_STORED_ARTIFACT_BYTES as i64 + 1, &artifact.id],
                )
                .unwrap();
        }

        let error = store.read_artifact(&artifact.id).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("above the 512 MiB artifact limit")
        );

        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reimport_fails_closed_when_content_addressed_file_is_corrupt() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let bytes = crate::glb::test_png_with_dimensions(1, 1);
        let original = store.import_asset("source.png", &bytes).unwrap();
        let path = store.artifact_path(&original.artifacts[0].id).unwrap();
        let mut corrupted = bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 1;
        fs::write(&path, &corrupted).unwrap();

        let error = store.import_asset("same-content.png", &bytes).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("existing data was left untouched")
        );
        assert_eq!(fs::read(&path).unwrap(), corrupted);
        assert_eq!(store.list_assets(10).unwrap().len(), 1);

        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn imports_derived_asset_and_secondary_artifact_atomically() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let source_bytes = crate::glb::test_png_with_dimensions(1, 1);
        let source = store.import_asset("source.png", &source_bytes).unwrap();
        let preview = crate::glb::test_png_with_dimensions(1, 1);
        let quad_obj = b"v 0 0 0\nf 1 2 3 4\n";
        let result = store
            .import_derived_asset_with_artifacts(
                "retopology.png",
                &preview,
                &source.id,
                serde_json::Value::Null,
                &[("quad_topology", "model/obj", quad_obj)],
            )
            .unwrap();
        assert_eq!(result.artifacts.len(), 2);
        assert_eq!(result.artifacts[0].sha256, result.sha256);
        assert_eq!(result.artifacts[0].kind, "derived");
        let obj = result
            .artifacts
            .iter()
            .find(|artifact| artifact.kind == "quad_topology")
            .unwrap();
        assert_eq!(store.read_artifact(&obj.id).unwrap().bytes, quad_obj);
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_invalid_files_and_pathless_names() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        assert!(store.import_asset("", b"not a supported asset").is_err());
        assert!(store.import_asset("../", b"not a supported asset").is_err());
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_malformed_png_before_writing_artifacts_or_asset_rows() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();

        let error = store
            .import_asset("truncated.png", b"\x89PNG\r\n\x1a\n")
            .unwrap_err();
        assert!(matches!(error, CoreError::InvalidInput(_)));
        assert!(store.list_assets(10).unwrap().is_empty());
        assert!(fs::read_dir(&store.artifact_root).unwrap().next().is_none());

        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn scans_can_run_during_a_write_and_do_not_see_uncommitted_data() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let png = crate::glb::test_png_with_dimensions(1, 1);
        store.import_asset("before.png", &png).unwrap();
        std::thread::scope(|scope| {
            let mut conn = store.connection.lock().unwrap();
            let tx = conn.transaction().unwrap();
            tx.execute("UPDATE assets SET name='after.png'", [])
                .unwrap();
            let reader = &store;
            let (send, receive) = std::sync::mpsc::channel();
            scope.spawn(move || {
                let page = reader
                    .list_assets_page(10, None, Some("BEFORE"), None, None)
                    .unwrap();
                let status = reader.library_status(None).unwrap();
                let _ = send.send((page.items.len(), status.stored_bytes));
            });
            let observed = receive.recv_timeout(std::time::Duration::from_secs(5));
            tx.commit().unwrap();
            drop(conn);
            assert_eq!(observed.unwrap(), (1, png.len() as i64));
        });
        assert_eq!(
            store
                .list_assets_page(10, None, Some("after"), None, None)
                .unwrap()
                .items
                .len(),
            1
        );
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn job_lists_preserve_input_names_payloads_and_runtime_filters() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let source = store
            .import_asset("입력.png", &crate::glb::test_png_with_dimensions(1, 1))
            .unwrap();
        let job = store
            .create_running_job(
                "model.generate",
                Some(&source.id),
                &json!({"backend_id":"test"}),
            )
            .unwrap();
        store
            .update_running_job_stage(&job.id, "prepare_references")
            .unwrap();
        store
            .finish_job(&job.id, Ok(json!({"asset_id":"result"})))
            .unwrap();
        let saved = store.get_job(&job.id).unwrap().unwrap();
        assert_eq!(saved.input_asset_name.as_deref(), Some("입력.png"));
        assert_eq!(saved.result.as_ref().unwrap()["asset_id"], "result");
        for list in [store.list_jobs(20), store.list_dashboard_jobs(20, None)] {
            assert_eq!(json!(list.unwrap()), json!([saved]));
        }
        for backend in [
            "test", "other", "test", "test", "test", "test", "test", "test",
        ] {
            store
                .create_job(
                    "runtime.models.install",
                    None,
                    &json!({"backend_id":backend}),
                )
                .unwrap();
        }
        let runtime = store.list_runtime_jobs("test").unwrap();
        assert_eq!(runtime.len(), 6);
        assert!(runtime.iter().all(|job| job.parameters["backend_id"] == "test" && job.input_asset_name.is_none()));
        assert!(runtime.windows(2).all(|pair| (&pair[0].updated_at, &pair[0].id) > (&pair[1].updated_at, &pair[1].id)));
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn dashboard_keeps_active_jobs_outside_the_paginated_history_limit() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let active = store
            .create_job("image.generate", None, &json!({}))
            .unwrap();
        let mut completed = Vec::new();
        for _ in 0..3 {
            let job = store.create_job("mesh.cleanup", None, &json!({})).unwrap();
            store.cancel_job(&job.id).unwrap();
            completed.push(job.id);
        }
        completed.sort_by(|left, right| right.cmp(left));
        store
            .connection
            .lock()
            .unwrap()
            .execute(
                "UPDATE jobs SET updated_at = '2000' WHERE state = 'cancelled'",
                [],
            )
            .unwrap();

        let first = store.list_dashboard_jobs(2, None).unwrap();
        assert_eq!(first.len(), 3);
        assert_eq!(first[0].id, active.id);
        assert_eq!(first[1].id, completed[0]);
        assert_eq!(first[2].id, completed[1]);
        let older = store.list_dashboard_jobs(2, Some(&first[2].id)).unwrap();
        assert_eq!(older.len(), 1);
        assert_eq!(older[0].id, completed[2]);
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn migrates_older_jobs_and_preserves_start_time_and_last_running_stage() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let queued = store
            .create_job("image.generate", None, &json!({}))
            .unwrap();
        store
            .connection
            .lock()
            .unwrap()
            .execute_batch(
                "DROP TRIGGER job_steps_on_insert; DROP TRIGGER job_steps_on_update;
                 DROP TABLE job_commands; DROP TABLE job_steps;
                 ALTER TABLE jobs DROP COLUMN started_at; ALTER TABLE jobs DROP COLUMN stage;",
            )
            .unwrap();
        drop(store);

        let store = Store::open(&dir).unwrap();
        let migrated = store.get_job(&queued.id).unwrap().unwrap();
        assert_eq!(migrated.created_at, queued.created_at);
        assert!(migrated.started_at.is_none() && migrated.stage.is_none());
        assert!(store.job_steps(&queued.id).unwrap().is_empty());
        let running = store
            .update_job(&queued.id, JobState::Running, 5, None, None)
            .unwrap();
        assert_eq!(running.started_at.as_ref(), Some(&running.updated_at));
        store
            .update_running_job_stage(&queued.id, "texture_flow")
            .unwrap();
        let failed = store
            .update_job(&queued.id, JobState::Failed, 100, None, None)
            .unwrap();
        assert_eq!(failed.stage.as_deref(), Some("texture_flow"));
        assert_eq!(failed.started_at, running.started_at);

        store
            .update_running_job_stage(&queued.id, "save_model")
            .unwrap();
        let persisted = store.get_job(&queued.id).unwrap().unwrap();
        assert_eq!(persisted.stage, failed.stage);
        assert_eq!(persisted.updated_at, failed.updated_at);
        let steps = store.job_steps(&queued.id).unwrap();
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[1].stage.as_deref(), Some("texture_flow"));
        assert_eq!(steps[2].state, JobState::Failed);
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn lists_persisted_jobs_by_latest_update_with_a_bounded_limit() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let older = store.create_job("mesh.cleanup", None, &json!({})).unwrap();
        let active = store.create_job("mesh.simplify", None, &json!({})).unwrap();
        store
            .update_job(&active.id, JobState::Running, 25, None, None)
            .unwrap();
        let middle = store.create_job("mesh.compress", None, &json!({})).unwrap();

        {
            let connection = store.connection.lock().unwrap();
            for (id, updated_at) in [
                (&older.id, "000000000000001"),
                (&middle.id, "000000000000002"),
                (&active.id, "000000000000003"),
            ] {
                connection
                    .execute(
                        "UPDATE jobs SET updated_at=?1 WHERE id=?2",
                        rusqlite::params![updated_at, id],
                    )
                    .unwrap();
            }
        }

        let limited = store.list_jobs(2).unwrap();
        assert_eq!(limited.len(), 2);
        assert_eq!(limited[0].id, active.id);
        assert_eq!(limited[0].state, JobState::Running);
        assert_eq!(limited[1].id, middle.id);
        assert_eq!(store.list_jobs(0).unwrap().len(), 1);
        assert_eq!(store.list_jobs(500).unwrap().len(), 3);
        drop(store);

        let reopened = Store::open(&dir).unwrap();
        let persisted = reopened.list_jobs(10).unwrap();
        assert_eq!(
            persisted
                .iter()
                .map(|job| job.id.as_str())
                .collect::<Vec<_>>(),
            vec![active.id.as_str(), middle.id.as_str(), older.id.as_str()]
        );
        assert_eq!(
            reopened.get_job(&active.id).unwrap().unwrap().state,
            JobState::Running
        );
        drop(reopened);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn persists_job_state_and_enforces_transitions() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let job = store
            .create_job("mesh.simplify", None, &json!({ "target_triangles": 100 }))
            .unwrap();
        assert_eq!(job.state, JobState::Queued);
        let running = store
            .update_job(&job.id, JobState::Running, 15, None, None)
            .unwrap();
        assert_eq!(running.progress, 15);
        assert!(
            store
                .update_job(&job.id, JobState::Succeeded, 100, None, None)
                .is_err()
        );
        let validating = store
            .update_job(&job.id, JobState::Validating, 90, None, None)
            .unwrap();
        assert_eq!(validating.state, JobState::Validating);
        let complete = store
            .update_job(
                &job.id,
                JobState::Succeeded,
                100,
                Some(json!({"ok":true})),
                None,
            )
            .unwrap();
        assert_eq!(complete.result, Some(json!({ "ok": true })));
        assert!(
            store
                .update_job(&job.id, JobState::Failed, 100, None, None)
                .is_err()
        );
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn recovery_marks_only_interrupted_jobs_failed_and_is_idempotent() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();

        let queued = store.create_job("mesh.simplify", None, &json!({})).unwrap();
        let running = store.create_job("mesh.cleanup", None, &json!({})).unwrap();
        store
            .update_job(&running.id, JobState::Running, 25, None, None)
            .unwrap();
        let validating = store.create_job("uv.unwrap", None, &json!({})).unwrap();
        store
            .update_job(&validating.id, JobState::Running, 75, None, None)
            .unwrap();
        store
            .update_job(&validating.id, JobState::Validating, 90, None, None)
            .unwrap();

        let cancelled = store
            .create_job("mesh.separate_parts", None, &json!({}))
            .unwrap();
        store.cancel_job(&cancelled.id).unwrap();
        let succeeded = store.create_job("mesh.compress", None, &json!({})).unwrap();
        store
            .update_job(&succeeded.id, JobState::Running, 80, None, None)
            .unwrap();
        store
            .update_job(&succeeded.id, JobState::Validating, 90, None, None)
            .unwrap();
        store
            .update_job(
                &succeeded.id,
                JobState::Succeeded,
                100,
                Some(json!({"asset_id":"asset-existing"})),
                None,
            )
            .unwrap();
        let failed = store
            .create_job("image.generate", None, &json!({}))
            .unwrap();
        store
            .update_job(&failed.id, JobState::Running, 30, None, None)
            .unwrap();
        store
            .update_job(
                &failed.id,
                JobState::Failed,
                100,
                None,
                Some(json!({"message":"known failure"})),
            )
            .unwrap();
        drop(store);

        // Recovery is an explicit operator action after the prior process exits.
        let store = Store::open(&dir).unwrap();
        let recovered = store.recover_interrupted_jobs().unwrap();
        assert_eq!(recovered.len(), 3);

        for (id, previous_state) in [
            (&queued.id, "queued"),
            (&running.id, "running"),
            (&validating.id, "validating"),
        ] {
            let job = store.get_job(id).unwrap().unwrap();
            assert_eq!(job.state, JobState::Failed);
            assert_eq!(job.progress, 100);
            let error = job.error.unwrap();
            assert_eq!(error["code"], "interrupted");
            assert_eq!(error["previous_state"], previous_state);
            assert!(
                error["message"]
                    .as_str()
                    .unwrap()
                    .contains("inspect existing assets")
            );
        }

        assert_eq!(
            store.get_job(&cancelled.id).unwrap().unwrap().state,
            JobState::Cancelled
        );
        let succeeded = store.get_job(&succeeded.id).unwrap().unwrap();
        assert_eq!(succeeded.state, JobState::Succeeded);
        assert_eq!(succeeded.result, Some(json!({"asset_id":"asset-existing"})));
        let failed = store.get_job(&failed.id).unwrap().unwrap();
        assert_eq!(failed.state, JobState::Failed);
        assert_eq!(failed.error, Some(json!({"message":"known failure"})));
        assert!(store.recover_interrupted_jobs().unwrap().is_empty());
        assert!(store.list_assets(10).unwrap().is_empty());

        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cancellation_is_terminal_and_cannot_cross_the_asset_commit_boundary() {
        let dir = temp_dir();
        let store = Store::open(&dir).unwrap();
        let queued = store.create_job("mesh.simplify", None, &json!({})).unwrap();
        assert_eq!(
            store.cancel_job(&queued.id).unwrap().state,
            JobState::Cancelled
        );

        let active = store.create_job("mesh.simplify", None, &json!({})).unwrap();
        store
            .update_job(&active.id, JobState::Running, 10, None, None)
            .unwrap();
        assert!(store.request_job_cancellation(&active.id, true).is_err());
        assert_eq!(
            store.get_job(&active.id).unwrap().unwrap().state,
            JobState::Running
        );
        assert_eq!(
            store.cancel_job(&active.id).unwrap().state,
            JobState::Cancelling
        );
        assert_eq!(
            store.cancel_job(&active.id).unwrap().state,
            JobState::Cancelling
        );
        assert!(store.job_cancellation_requested(&active.id).unwrap());
        assert!(
            store
                .update_job(&active.id, JobState::Validating, 90, None, None)
                .is_err()
        );
        store
            .update_job(&active.id, JobState::Cancelled, 100, None, None)
            .unwrap();
        assert!(
            store
                .update_job(&active.id, JobState::Running, 5, None, None)
                .is_err()
        );

        let saving = store
            .create_job("image.generate", None, &json!({}))
            .unwrap();
        store
            .update_job(&saving.id, JobState::Running, 5, None, None)
            .unwrap();
        store
            .update_job(&saving.id, JobState::Validating, 90, None, None)
            .unwrap();
        assert!(store.cancel_job(&saving.id).is_err());
        assert_eq!(
            store.get_job(&saving.id).unwrap().unwrap().state,
            JobState::Validating
        );
        let runtime = store
            .create_job("runtime.pixal3d.install_models", None, &json!({}))
            .unwrap();
        store
            .update_job(&runtime.id, JobState::Running, 5, None, None)
            .unwrap();
        assert_eq!(
            store.cancel_job(&runtime.id).unwrap().state,
            JobState::Cancelling
        );
        store
            .finish_job(
                &runtime.id,
                Err(CoreError::OperationUnavailable("worker exited".into())),
            )
            .unwrap();
        assert_eq!(
            store.get_job(&runtime.id).unwrap().unwrap().state,
            JobState::Cancelled
        );
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }
}
