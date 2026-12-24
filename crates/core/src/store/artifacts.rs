//! Immutable files, addressed by their SHA-256.
use super::*;

pub(super) const MAX_STORED_ARTIFACT_BYTES: u64 = crate::MAX_ASSET_BYTES as u64;

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Artifact {
    pub id: String,
    pub kind: String,
    pub sha256: String,
    pub byte_size: u64,
    pub mime_type: String,
}

#[derive(Debug, Clone)]
pub struct ArtifactContent {
    pub artifact: Artifact,
    pub bytes: Vec<u8>,
}

pub(super) struct StagedArtifact<'a> {
    pub(super) temporary: Option<PathBuf>,
    pub(super) destination: PathBuf,
    bytes: &'a [u8],
    pub(super) sha256: String,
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
    pub(super) fn publish(mut self) -> CoreResult<()> {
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

impl Store {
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

    pub(super) fn insert_artifact(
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
    pub(super) fn existing_artifact_path(&self, hash: &str) -> CoreResult<Option<PathBuf>> {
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
    pub(super) fn stored_path(&self, hash: &str) -> CoreResult<PathBuf> {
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

    pub(super) fn artifact_path_for_hash(&self, hash: &str) -> PathBuf {
        self.artifact_root.join(&hash[..2]).join(hash)
    }

    /// Write bytes that must hash to an already recorded content key. Never
    /// overwrites a concurrent writer.
    pub(super) fn restore_content(&self, sha256: &str, bytes: &[u8]) -> CoreResult<()> {
        let staged = self.stage(bytes)?;
        if staged.sha256 != sha256 {
            return Err(CoreError::InvalidInput(
                "The file content does not match its recorded SHA-256.".into(),
            ));
        }
        staged.publish()
    }

    /// Hash the payload once and write it next to its content-addressed path.
    pub(super) fn stage<'a>(&self, bytes: &'a [u8]) -> CoreResult<StagedArtifact<'a>> {
        let sha256 = sha256_hex(bytes);
        StagedArtifact::prepare(self.artifact_path_for_hash(&sha256), sha256, bytes)
    }
}

pub(super) fn read_bounded_artifact_path(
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
