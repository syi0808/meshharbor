//! Library organization belongs to the root item, never an individual version.
use super::*;
use schemars::JsonSchema;

// Older server jobs recorded all views, but only the first was linked via
// source_asset_id. Only recover unambiguous links to surviving images.
pub(super) fn migrate_model_views(tx: &Transaction<'_>) -> CoreResult<()> {
    if tx.table_exists(None, "model_views")? {
        return Ok(());
    }
    tx.execute_batch(
        "CREATE TABLE model_views (
            model_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
            image_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
            PRIMARY KEY(model_id,image_id)
         );
         CREATE INDEX model_views_image_idx ON model_views(image_id);
         INSERT OR IGNORE INTO model_views(model_id,image_id)
         SELECT model.id, image.id FROM jobs j
         JOIN assets model ON model.id=json_extract(j.result_json,'$.asset_id')
         JOIN json_each(j.parameters_json,'$.view_input.references') ref
         JOIN assets image ON image.id=CASE WHEN ref.type='object' THEN json_extract(ref.value,'$.asset_id') END
         WHERE j.operation IN ('model.generate','image.generate') AND j.state='succeeded'
           AND model.id=model.model_id AND model.source_asset_id=j.input_asset_id
           AND json_extract(j.parameters_json,'$.view_input.references[0].asset_id')=j.input_asset_id
           AND image.kind='image';",
    )?;
    Ok(())
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct LibraryStatus {
    pub stored_bytes: i64,
    pub trash_bytes: i64,
    pub trash_count: i64,
    /// Files still awaiting cleanup after a previous confirmed purge.
    pub pending_deletions: i64,
    /// CLI-only audit. Untracked content is never implicitly selected for deletion.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub untracked_artifacts: Vec<String>,
    pub trash: Vec<TrashEntry>,
    pub next_cursor: Option<String>,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct TrashEntry {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub versions: i64,
    /// One retained model that prevents permanent removal of this image.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required_by: Option<String>,
    /// Only the offline CLI scans for missing files.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub missing_artifacts: Vec<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum LibraryAction {
    Rename { name: String },
    Trash,
    Restore,
}

pub(crate) fn trashed_model_error() -> CoreError {
    CoreError::Conflict(
        "This model is in Trash. Restore it in Inventory → Manage before editing.".into(),
    )
}

// The worker may have loaded its input before another client moved it to Trash.
// Always check the root under the same write transaction that publishes a change.
pub(super) fn require_active_model(tx: &Transaction<'_>, root: &str) -> CoreResult<()> {
    if tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM library_items WHERE root_id=?1 AND trashed=1)",
        [root],
        |row| row.get::<_, bool>(0),
    )? {
        return Err(trashed_model_error());
    }
    Ok(())
}

impl Store {
    pub fn organize(&self, id: &str, action: LibraryAction) -> CoreResult<Asset> {
        let mut conn = self.writer();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let asset = Self::read_asset(&tx, id)?
            .ok_or_else(|| CoreError::NotFound("Library item not found.".into()))?;
        let root = asset.model.as_ref().map_or(id, |model| model.id.as_str());
        match action {
            LibraryAction::Rename { name } => {
                if asset.trashed {
                    return Err(trashed_model_error());
                }
                let name = name.trim();
                if asset.model.is_none()
                    || name.is_empty()
                    || name.len() > MAX_FILENAME_BYTES
                    || name.contains(['/', '\\'])
                    || name.chars().any(char::is_control)
                    || matches!(name, "." | "..")
                {
                    return Err(CoreError::InvalidInput(
                        "Choose a model name of 1–240 UTF-8 bytes without path separators.".into(),
                    ));
                }
                tx.execute(
                    "INSERT INTO library_items(root_id,label) VALUES (?1,?2)
                    ON CONFLICT(root_id) DO UPDATE SET label=excluded.label",
                    params![root, name],
                )?;
            }
            LibraryAction::Trash | LibraryAction::Restore => {
                tx.execute(
                    "INSERT INTO library_items(root_id,trashed) VALUES (?1,?2)
                    ON CONFLICT(root_id) DO UPDATE SET trashed=excluded.trashed",
                    params![root, matches!(action, LibraryAction::Trash)],
                )?;
            }
        }
        let updated = Self::read_asset(&tx, id)?
            .ok_or_else(|| CoreError::NotFound("Library item not found.".into()))?;
        tx.commit()?;
        Ok(updated)
    }

    pub fn library_status(&self, cursor: Option<&str>) -> CoreResult<LibraryStatus> {
        self.read_library_status(cursor, false)
    }

    /// The CLI needs the whole list. Use one read snapshot and aggregate the
    /// library only once regardless of the number of trashed items.
    pub fn library_overview(&self) -> CoreResult<LibraryStatus> {
        self.read_library_status(None, true)
    }

    fn read_library_status(&self, cursor: Option<&str>, all: bool) -> CoreResult<LibraryStatus> {
        let conn = lock(&self.scan_reader);
        let tx = conn.unchecked_transaction()?;
        // Count shared files once, and only count a file as reclaimable when
        // every reference is in the trash.
        let (stored_bytes, trash_bytes) = tx.query_row(
            "SELECT COALESCE(SUM(size),0),COALESCE(SUM(size*removed),0) FROM (
                SELECT MAX(f.byte_size) size, MIN(COALESCE(l.trashed,0)) removed
                FROM artifacts f JOIN assets a ON a.id=f.asset_id
                LEFT JOIN library_items l ON l.root_id=COALESCE(a.model_id,a.id) GROUP BY f.sha256
            )",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let trash_count = tx.query_row(
            "SELECT COUNT(*) FROM library_items WHERE trashed=1",
            [],
            |r| r.get(0),
        )?;
        let pending_deletions = tx.query_row(
            "SELECT COUNT(*) FROM pending_artifact_deletions
             WHERE sha256 NOT IN (SELECT sha256 FROM artifacts)",
            [],
            |r| r.get(0),
        )?;
        let mut trash = tx
            .prepare(
                "SELECT l.root_id, COALESCE(l.label,a.name), a.kind,
                    CASE WHEN a.model_id IS NULL THEN 1
                         ELSE (SELECT COUNT(*) FROM assets WHERE model_id=l.root_id) END,
                    CASE WHEN a.kind='image' THEN (
                        SELECT COALESCE(label, model.name) FROM assets model
                        LEFT JOIN library_items kept ON kept.root_id=model.id
                        WHERE model.id IN (
                            SELECT id FROM assets WHERE source_asset_id=a.id
                            UNION SELECT model_id FROM model_views WHERE image_id=a.id
                        ) AND COALESCE(kept.trashed,0)=0 ORDER BY model.id LIMIT 1
                    ) END
                 FROM library_items l JOIN assets a ON a.id=l.root_id
                 WHERE l.trashed=1 AND l.root_id>?1 ORDER BY l.root_id LIMIT ?2",
            )?
            .query_map(
                params![cursor.unwrap_or(""), if all { -1 } else { 51 }],
                |row| {
                    Ok(TrashEntry {
                        id: row.get(0)?,
                        name: row.get(1)?,
                        kind: row.get(2)?,
                        versions: row.get(3)?,
                        required_by: row.get(4)?,
                        missing_artifacts: vec![],
                    })
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;
        let next_cursor = (!all && trash.len() > 50).then(|| trash[49].id.clone());
        let mut untracked_artifacts = Vec::new();
        if all {
            untracked_artifacts = self.untracked_artifacts(&tx)?;
            let mut files = tx.prepare(
                "SELECT l.root_id,f.id,f.sha256 FROM library_items l
                 JOIN assets a ON COALESCE(a.model_id,a.id)=l.root_id
                 JOIN artifacts f ON f.asset_id=a.id WHERE l.trashed=1",
            )?;
            let mut rows = files.query([])?;
            while let Some(row) = rows.next()? {
                let root: String = row.get(0)?;
                let hash: String = row.get(2)?;
                if self.existing_artifact_path(&hash)?.is_none()
                    && let Ok(index) = trash.binary_search_by(|entry| entry.id.cmp(&root))
                {
                    trash[index].missing_artifacts.push(row.get(1)?);
                }
            }
        } else {
            trash.truncate(50);
        }
        tx.commit()?;
        Ok(LibraryStatus {
            stored_bytes,
            trash_bytes,
            trash_count,
            pending_deletions,
            untracked_artifacts,
            trash,
            next_cursor,
        })
    }

    fn untracked_artifacts(&self, tx: &Transaction<'_>) -> CoreResult<Vec<String>> {
        if !fs::symlink_metadata(&self.artifact_root)?.is_dir() {
            return Err(CoreError::Conflict(
                "Expected a regular artifact directory.".into(),
            ));
        }
        let known = tx
            .prepare("SELECT sha256 FROM artifacts UNION ALL SELECT sha256 FROM pending_artifact_deletions")?
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<Result<std::collections::HashSet<_>, _>>()?;
        let mut untracked = Vec::new();
        for shard in fs::read_dir(&self.artifact_root)? {
            let shard = shard?;
            if !shard.file_type()?.is_dir() || shard.file_name().len() != 2 {
                continue;
            }
            for entry in fs::read_dir(shard.path())? {
                let entry = entry?;
                let Ok(hash) = entry.file_name().into_string() else {
                    continue;
                };
                if !known.contains(&hash)
                    && entry.file_type()?.is_file()
                    && self
                        .stored_path(&hash)
                        .is_ok_and(|path| path == entry.path())
                {
                    untracked.push(hash);
                }
            }
        }
        untracked.sort_unstable();
        Ok(untracked)
    }

    /// Permanently delete what is in Trash and return how many files were removed.
    /// Refused if Trash no longer holds the `expected_items` the owner agreed to.
    ///
    /// Other processes may keep using the library: files are only published and
    /// deleted by whoever holds the database's write transaction.
    pub fn empty_trash(&self, expected_items: Option<u64>) -> CoreResult<u64> {
        self.purge_with(expected_items, |path| fs::remove_file(path))
    }

    fn purge_with(
        &self,
        expected_items: Option<u64>,
        remove: impl Fn(&Path) -> std::io::Result<()>,
    ) -> CoreResult<u64> {
        let mut conn = self.writer();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let items: i64 = tx.query_row(
            "SELECT COUNT(*) FROM library_items WHERE trashed=1",
            [],
            |row| row.get(0),
        )?;
        if expected_items.is_some_and(|expected| expected != items as u64) {
            return Err(CoreError::Conflict(
                "Trash changed since it was shown. Check its items again before emptying it."
                    .into(),
            ));
        }
        tx.execute_batch(
            "CREATE TEMP TABLE removed(id TEXT PRIMARY KEY);
            INSERT INTO removed SELECT id FROM assets WHERE COALESCE(model_id,id)
                IN (SELECT root_id FROM library_items WHERE trashed=1);",
        )?;
        let blocked: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM assets WHERE source_asset_id IN removed AND id NOT IN removed)
             OR EXISTS(SELECT 1 FROM model_views WHERE image_id IN removed AND model_id NOT IN removed)
             OR EXISTS(SELECT 1 FROM jobs WHERE state NOT IN ('failed','cancelled','succeeded'))",
            [],
            |row| row.get(0),
        )?;
        if blocked {
            return Err(CoreError::Conflict(
                "Keep reference images used by other assets and finish or recover unfinished jobs before emptying Trash.".into(),
            ));
        }
        // Record the intent in the same commit that removes the last reference.
        // A failed or interrupted purge can be retried, but a subsequent import
        // may have adopted the same file in the meantime.
        tx.execute_batch(
            "INSERT OR IGNORE INTO pending_artifact_deletions SELECT sha256 FROM artifacts WHERE asset_id IN removed;
             DELETE FROM pending_artifact_deletions WHERE sha256 IN (
                 SELECT sha256 FROM artifacts WHERE asset_id NOT IN removed
             );",
        )?;
        let files = tx
            .prepare("SELECT sha256 FROM pending_artifact_deletions")?
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        let paths = files
            .iter()
            .map(|hash| self.existing_artifact_path(hash))
            .collect::<CoreResult<Vec<_>>>()?;
        tx.execute_batch(
            "UPDATE jobs SET input_asset_id=NULL WHERE input_asset_id IN removed;
            DELETE FROM model_views WHERE model_id IN removed;
            DELETE FROM library_items WHERE root_id IN removed;
            DELETE FROM model_heads WHERE model_id IN removed;
            DELETE FROM artifacts WHERE asset_id IN removed;
            UPDATE assets SET source_asset_id=NULL,model_id=NULL WHERE id IN removed;
            DELETE FROM assets WHERE id IN removed;
            DROP TABLE removed;",
        )?;
        tx.commit()?;
        drop(conn);
        let mut failures = 0;
        let mut removed_files = 0;
        let files = files.into_iter().zip(paths).collect::<Vec<_>>();
        // Let other writes in between, as deleting many files can take a while.
        for batch in files.chunks(64) {
            let mut conn = self.writer();
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            for (hash, path) in batch {
                // An import may have adopted the file since the last commit. No other
                // can until this one, because it needs the write transaction too.
                let adopted: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM artifacts WHERE sha256=?1)",
                    [hash],
                    |row| row.get(0),
                )?;
                if let (false, Some(path)) = (adopted, path) {
                    match remove(path) {
                        Ok(()) => {
                            crate::repart::forget_views(&self.root, hash);
                            removed_files += 1;
                        }
                        // Already gone, perhaps in a purge that was interrupted here.
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(_) => {
                            failures += 1;
                            continue;
                        }
                    }
                }
                tx.execute(
                    "DELETE FROM pending_artifact_deletions WHERE sha256=?1",
                    [hash],
                )?;
            }
            tx.commit()?;
        }
        if failures > 0 {
            return Err(CoreError::Conflict(format!(
                "Trash entries removed, but {failures} unreferenced files could not be deleted. Fix file access, then empty Trash again."
            )));
        }
        Ok(removed_files)
    }

    /// Create a portable snapshot of the SQLite inventory, history and
    /// verified immutable files. No API keys, environments or caches.
    pub fn backup_snapshot(&self, destination: &Path) -> CoreResult<()> {
        self.snapshot_to(destination)?;
        fs::write(
            destination.join("meshharbor-backup-v1"),
            b"MeshHarbor library snapshot",
        )?;
        Ok(())
    }

    pub fn restore_snapshot(backup: &Path, destination: &Path) -> CoreResult<()> {
        if !backup.join("meshharbor-backup-v1").is_file() {
            return Err(CoreError::InvalidInput(
                "Choose a completed MeshHarbor backup.".into(),
            ));
        }
        // Snapshots are written without a journal. The bundled SQLite can return
        // stale process memory when a crafted one is present (CVE-2026-119375).
        for journal in ["meshharbor.sqlite3-wal", "meshharbor.sqlite3-journal"] {
            if fs::symlink_metadata(backup.join(journal)).is_ok() {
                return Err(CoreError::InvalidInput(format!(
                    "This backup contains an unexpected {journal} file. Choose an unmodified MeshHarbor backup."
                )));
            }
        }
        let connection = Connection::open_with_flags(
            backup.join("meshharbor.sqlite3"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        schema::check_version(&connection)?;
        let store = Self::from_connection(backup.into(), connection)?;
        store.snapshot_to(destination)
    }

    fn snapshot_to(&self, destination: &Path) -> CoreResult<()> {
        if destination.try_exists()? {
            return Err(CoreError::Conflict(
                "Choose a new destination directory.".into(),
            ));
        }
        // Copy privately, then publish the database last. Failed verification
        // must never expose a half-restored store or remove a user's directory.
        let staging =
            destination.with_file_name(format!(".meshharbor-snapshot-{}", Uuid::new_v4()));
        private_directory().create(&staging)?;
        let result = self.copy_snapshot(&staging).and_then(|()| {
            private_directory().create(destination)?;
            let artifacts = staging.join("artifacts");
            if artifacts.try_exists()? {
                fs::rename(artifacts, destination.join("artifacts"))?;
            }
            fs::rename(
                staging.join("meshharbor.sqlite3"),
                destination.join("meshharbor.sqlite3"),
            )?;
            Ok(())
        });
        let _ = fs::remove_dir_all(staging);
        result
    }

    fn copy_snapshot(&self, destination: &Path) -> CoreResult<()> {
        let db = destination.join("meshharbor.sqlite3");
        let db_name = db
            .to_str()
            .ok_or_else(|| CoreError::InvalidInput("Use a UTF-8 destination path.".into()))?;
        let conn = self.writer();
        conn.execute("VACUUM INTO ?1", [db_name])?;
        drop(conn);
        let snapshot =
            Connection::open_with_flags(&db, rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        // The private copy never includes unreferenced files. Do not carry a
        // source directory's deletion requests into a different library.
        if snapshot.table_exists(None, "pending_artifact_deletions")? {
            snapshot.execute("DELETE FROM pending_artifact_deletions", [])?;
        }
        let integrity: String =
            snapshot.query_row("PRAGMA integrity_check(1)", [], |row| row.get(0))?;
        if integrity != "ok" || snapshot.prepare("PRAGMA foreign_key_check")?.exists([])? {
            return Err(CoreError::Conflict(
                "Library database verification failed.".into(),
            ));
        }
        let mut stmt =
            snapshot.prepare("SELECT sha256,byte_size FROM artifacts GROUP BY sha256,byte_size")?;
        for row in stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64))
        })? {
            let (hash, size) = row?;
            let source = self.stored_path(&hash)?;
            let target = destination.join("artifacts").join(&hash[..2]).join(&hash);
            let bytes = read_bounded_artifact_path(&source, size, "Backup file")?;
            if sha256_hex(&bytes) != hash {
                return Err(CoreError::Conflict(
                    "Backup file failed SHA-256 verification.".into(),
                ));
            }
            fs::create_dir_all(target.parent().expect("hash parent"))?;
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(target)?;
            out.write_all(&bytes)?;
            out.sync_all()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GenerationReference, GenerationViewMode, OrbitCamera, PosedGenerationInput};
    use serde_json::json;

    fn posed_input(store: &Store, mode: GenerationViewMode, count: u32) -> PosedGenerationInput {
        let references = (1..=count)
            .map(|width| GenerationReference {
                asset_id: store
                    .import_asset("view.png", &crate::glb::test_png_with_dimensions(width, 1))
                    .unwrap()
                    .id,
                camera: (mode == GenerationViewMode::Custom).then_some(OrbitCamera {
                    azimuth_degrees: width as f64 * 45.,
                    elevation_degrees: 0.,
                    distance: 1.,
                    fov_degrees: 45.,
                }),
            })
            .collect();
        let views = PosedGenerationInput { mode, references };
        views.validate().unwrap();
        views
    }

    fn generated_model(store: &Store, views: &PosedGenerationInput) -> Asset {
        let mesh = crate::glb::encode_position_only_glb(
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[0, 1, 2],
        )
        .unwrap();
        store
            .import_generated_asset(
                (
                    "posed.glb",
                    &mesh,
                    crate::glb::validate_generated_glb(&mesh).unwrap(),
                ),
                Some(&views.references[0].asset_id),
                Some(views),
                json!({}),
                None,
            )
            .unwrap()
    }

    #[test]
    fn every_view_is_protected_until_all_dependent_models_are_trashed() {
        use GenerationViewMode::*;
        for (mode, count) in [(Four, 4), (Six, 6), (Custom, 3)] {
            let root = super::super::tests::temp_dir();
            let store = Store::open(&root).unwrap();
            let views = posed_input(&store, mode, count);
            let first = generated_model(&store, &views);
            let second = generated_model(&store, &views);
            store.organize(&first.id, LibraryAction::Trash).unwrap();
            for view in views.references.iter().rev() {
                store
                    .organize(&view.asset_id, LibraryAction::Trash)
                    .unwrap();
                assert!(matches!(
                    store.empty_trash(None),
                    Err(CoreError::Conflict(_))
                ));
            }
            let status = store.library_overview().unwrap();
            assert_eq!(
                status
                    .trash
                    .iter()
                    .filter(|item| item.required_by.as_deref() == Some("posed.glb"))
                    .count(),
                count as usize
            );
            store.organize(&second.id, LibraryAction::Trash).unwrap();
            assert_eq!(store.empty_trash(None).unwrap(), u64::from(count) + 1);
            drop(store);
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn recovers_legacy_view_links_from_completed_jobs() {
        let root = super::super::tests::temp_dir();
        let store = Store::open(&root).unwrap();
        let views = posed_input(&store, GenerationViewMode::Four, 4);
        let model = generated_model(&store, &views);
        let job = store
            .create_running_job(
                "model.generate",
                Some(&views.references[0].asset_id),
                &json!({"view_input":views}),
            )
            .unwrap();
        store
            .finish_job(&job.id, Ok(json!({"asset_id":model.id})))
            .unwrap();
        store
            .connection
            .lock()
            .unwrap()
            .execute_batch("DROP TABLE model_views")
            .unwrap();
        drop(store);
        let store = Store::open(&root).unwrap();
        store
            .organize(&views.references[3].asset_id, LibraryAction::Trash)
            .unwrap();
        assert_eq!(
            store.library_status(None).unwrap().trash[0].required_by,
            Some(model.name)
        );
        assert!(matches!(
            store.empty_trash(None),
            Err(CoreError::Conflict(_))
        ));
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_deletions_survive_reopen_but_never_delete_reused_or_untracked_files() {
        let root = super::super::tests::temp_dir();
        let store = Store::open(&root).unwrap();
        let png = |width| crate::glb::test_png_with_dimensions(width, 1);
        let mut paths = Vec::new();
        for width in 1..=4 {
            let asset = store.import_asset("view.png", &png(width)).unwrap();
            paths.push(store.stored_path(&asset.sha256).unwrap());
            store.organize(&asset.id, LibraryAction::Trash).unwrap();
        }
        let result = store.purge_with(None, |path| {
            if path == paths[0] {
                fs::remove_file(path)
            } else {
                Err(std::io::ErrorKind::PermissionDenied.into())
            }
        });
        assert!(matches!(result, Err(CoreError::Conflict(_))));
        assert!(!paths[0].exists());
        drop(store);

        let store = Store::open(&root).unwrap();
        let status = store.library_overview().unwrap();
        assert_eq!((status.trash_count, status.pending_deletions), (0, 3));
        assert!(status.untracked_artifacts.is_empty());
        let backup = root.join("snapshot");
        store.backup_snapshot(&backup).unwrap();
        let restored = root.join("restored");
        let journal = backup.join("meshharbor.sqlite3-wal");
        fs::write(&journal, b"not written by a backup").unwrap();
        assert!(matches!(
            Store::restore_snapshot(&backup, &restored),
            Err(CoreError::InvalidInput(message)) if message.contains("sqlite3-wal")
        ));
        assert!(!restored.exists());
        fs::remove_file(journal).unwrap();
        Store::restore_snapshot(&backup, &restored).unwrap();
        assert_eq!(
            Store::open(restored)
                .unwrap()
                .library_overview()
                .unwrap()
                .pending_deletions,
            0
        );

        // Completed unlink before a crash, plus a re-import before retry.
        fs::remove_file(&paths[1]).unwrap();
        let reused = store.import_asset("keep.png", &png(3)).unwrap();
        let orphan = sha256_hex(&png(5));
        let untracked = store.stored_path(&orphan).unwrap();
        store.restore_content(&orphan, &png(5)).unwrap();
        let preview = store.library_overview().unwrap();
        assert_eq!(preview.pending_deletions, 2);
        assert_eq!(preview.untracked_artifacts, [orphan]);
        assert!(
            store
                .library_status(None)
                .unwrap()
                .untracked_artifacts
                .is_empty()
        );
        assert_eq!(store.empty_trash(None).unwrap(), 1);
        assert!(!paths[3].exists());
        assert!(untracked.exists());
        assert_eq!(
            store.read_artifact(&reused.artifacts[0].id).unwrap().bytes,
            png(3)
        );
        assert_eq!(store.library_overview().unwrap().pending_deletions, 0);
        assert_eq!(store.empty_trash(None).unwrap(), 0);
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_purge_never_takes_a_file_that_an_import_is_adopting() {
        let root = super::super::tests::temp_dir();
        let store = Store::open(&root).unwrap();
        let png = crate::glb::test_png_with_dimensions(1, 1);
        let trash = |store: &Store| {
            let asset = store.import_asset("old.png", &png).unwrap();
            store.organize(&asset.id, LibraryAction::Trash).unwrap();
            asset
        };

        trash(&store);
        assert!(matches!(
            store.empty_trash(Some(2)),
            Err(CoreError::Conflict(message)) if message.contains("changed")
        ));
        // The import found the file, which is then deleted before it commits.
        let staged = store.stage(&png).unwrap();
        assert!(staged.temporary.is_none());
        assert_eq!(store.empty_trash(Some(1)).unwrap(), 1);
        let path = staged.destination.clone();
        assert!(!path.exists());
        staged.publish().unwrap();
        assert_eq!(fs::read(&path).unwrap(), png);

        // Another process with the same library imports while this one purges.
        std::thread::scope(|scope| {
            let importer = scope.spawn(|| {
                let other = Store::open(&root).unwrap();
                for _ in 0..40 {
                    let asset = other.import_asset("new.png", &png).unwrap();
                    let artifact = other.read_artifact(&asset.artifacts[0].id).unwrap();
                    assert_eq!(artifact.bytes, png);
                    other.organize(&asset.id, LibraryAction::Trash).unwrap();
                }
            });
            while !importer.is_finished() {
                store.empty_trash(None).unwrap();
                // SQLite has no queue, so leave the other process a turn.
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        });
        store.empty_trash(None).unwrap();
        assert!(!path.exists());
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn offline_preview_includes_every_page_and_missing_files_do_not_block_purge() {
        let root = super::super::tests::temp_dir();
        let store = Store::open(&root).unwrap();
        let png = crate::glb::test_png_with_dimensions(1, 1);
        for _ in 0..51 {
            let image = store.import_asset("image.png", &png).unwrap();
            store.organize(&image.id, LibraryAction::Trash).unwrap();
        }
        let first = store.library_status(None).unwrap();
        assert_eq!(first.trash.len(), 50);
        assert_eq!(
            store
                .library_status(first.next_cursor.as_deref())
                .unwrap()
                .trash
                .len(),
            1
        );
        let image = store.get_asset(&first.trash[0].id).unwrap().unwrap();
        let path = store.artifact_path(&image.artifacts[0].id).unwrap();
        fs::remove_file(&path).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("missing", &path).unwrap();
            assert!(store.empty_trash(None).is_err());
            fs::remove_file(&path).unwrap();
        }
        let preview = store.library_overview().unwrap();
        assert_eq!(preview.trash.len(), 51);
        assert!(preview.next_cursor.is_none());
        assert!(
            preview
                .trash
                .iter()
                .all(|item| item.missing_artifacts.len() == 1)
        );
        assert!(store.backup_snapshot(&root.join("backup")).is_err());
        assert_eq!(store.empty_trash(None).unwrap(), 0);
        assert!(store.library_overview().unwrap().trash.is_empty());
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn purging_requires_complete_dependencies_and_idle_jobs() {
        let root = super::super::tests::temp_dir();
        let store = Store::open(&root).unwrap();
        let image = store
            .import_asset("image.png", &crate::glb::test_png_with_dimensions(1, 1))
            .unwrap();
        let mesh = crate::glb::encode_position_only_glb(
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[0, 1, 2],
        )
        .unwrap();
        let model = store
            .import_generated_asset(
                (
                    "image-generated.glb",
                    &mesh,
                    crate::glb::validate_generated_glb(&mesh).unwrap(),
                ),
                Some(&image.id),
                None,
                json!({}),
                None,
            )
            .unwrap();
        store
            .organize(
                &model.id,
                LibraryAction::Rename {
                    name: "Name 1.2".into(),
                },
            )
            .unwrap();
        let source = store.get_asset(&model.id).unwrap().unwrap();
        let edited = store
            .save_mesh_version(&source, "cleaned", &mesh, json!({}), &[], None)
            .unwrap();
        assert_eq!(edited.name, "image-generated-cleaned.glb");
        store.organize(&image.id, LibraryAction::Trash).unwrap();
        assert!(matches!(
            store.empty_trash(None),
            Err(CoreError::Conflict(_))
        ));
        assert!(store.read_artifact(&image.artifacts[0].id).is_ok());
        let job = store
            .create_running_job("mesh.cleanup", Some(&model.id), &json!({}))
            .unwrap();
        store.organize(&model.id, LibraryAction::Trash).unwrap();
        assert!(matches!(
            store.empty_trash(None),
            Err(CoreError::Conflict(_))
        ));
        store.finish_job(&job.id, Ok(json!({}))).unwrap();
        assert_eq!(store.empty_trash(None).unwrap(), 2);
        assert!(
            store
                .get_job(&job.id)
                .unwrap()
                .unwrap()
                .input_asset_id
                .is_none()
        );
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn labels_and_trash_follow_branches_and_preserve_shared_files() {
        let root = super::super::tests::temp_dir();
        let store = Store::open(&root).unwrap();
        let mesh = crate::glb::encode_position_only_glb(
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[0, 1, 2],
        )
        .unwrap();
        let first = store.import_asset("panel.glb", &mesh).unwrap();
        let next = store
            .import_derived_asset("second.glb", &mesh, &first.id, json!({}))
            .unwrap();
        store
            .organize(
                &next.id,
                LibraryAction::Rename {
                    name: "나무".into(),
                },
            )
            .unwrap();
        let page = store
            .list_models_page(10, None, Some("나무"), None)
            .unwrap();
        assert_eq!(page.items[0].name, "second.glb");
        assert_eq!(page.items[0].model.as_ref().unwrap().name, "나무");
        store.organize(&next.id, LibraryAction::Trash).unwrap();
        assert!(
            store
                .list_assets_page(10, None, None, None, None)
                .unwrap()
                .items
                .is_empty()
        );
        // Even a worker holding the original non-trashed snapshot must fail at commit.
        let output = crate::glb::encode_position_only_glb(
            &[[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]],
            &[0, 1, 2],
        )
        .unwrap();
        let extra = b"unpublished";
        assert!(matches!(
            store.save_mesh_version(
                &next,
                "cleaned",
                &output,
                json!({}),
                &[("quad_topology", "model/obj", extra)],
                None
            ),
            Err(CoreError::Conflict(_))
        ));
        for bytes in [output.as_slice(), extra.as_slice()] {
            let path = store.artifact_path_for_hash(&sha256_hex(bytes));
            assert!(!path.exists());
            assert!(fs::read_dir(path.parent().unwrap()).unwrap().all(|entry| {
                !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".tmp-")
            }));
        }
        assert!(matches!(
            store.restore_model_version(&first.id, &first.id),
            Err(CoreError::Conflict(_))
        ));
        assert!(matches!(
            store.organize(
                &next.id,
                LibraryAction::Rename {
                    name: "changed".into()
                }
            ),
            Err(CoreError::Conflict(_))
        ));
        assert_eq!(
            store.read_artifact(&next.artifacts[0].id).unwrap().bytes,
            mesh
        );
        let status = store.library_status(None).unwrap();
        assert_eq!(status.trash[0].versions, 2);
        assert_eq!(status.trash_bytes, mesh.len() as i64);
        store.organize(&first.id, LibraryAction::Restore).unwrap();
        assert_eq!(
            store.list_models_page(10, None, None, None).unwrap().items[0].id,
            next.id
        );
        let copy = store.import_asset("copy.glb", &mesh).unwrap();
        store.organize(&first.id, LibraryAction::Trash).unwrap();
        assert_eq!(store.library_status(None).unwrap().trash_bytes, 0);
        assert_eq!(store.empty_trash(None).unwrap(), 0);
        assert!(store.get_asset(&first.id).unwrap().is_none());
        assert_eq!(
            store.read_artifact(&copy.artifacts[0].id).unwrap().bytes,
            mesh
        );
        store.organize(&copy.id, LibraryAction::Trash).unwrap();
        assert_eq!(store.empty_trash(None).unwrap(), 1);
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }
}
