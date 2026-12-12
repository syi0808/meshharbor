//! Library organization belongs to the root item, never an individual version.
use super::*;
use schemars::JsonSchema;

#[derive(Debug, Serialize, JsonSchema)]
pub struct LibraryStatus {
    pub stored_bytes: i64,
    pub trash_bytes: i64,
    pub trash_count: i64,
    pub trash: Vec<TrashEntry>,
    pub next_cursor: Option<String>,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct TrashEntry {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub versions: i64,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum LibraryAction {
    Rename { name: String },
    Trash,
    Restore,
}

impl Store {
    pub fn organize(&self, id: &str, action: LibraryAction) -> CoreResult<Asset> {
        let mut conn = self.connection.lock().expect("SQLite mutex poisoned");
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let asset = Self::read_asset(&tx, id)?
            .ok_or_else(|| CoreError::NotFound("Library item not found.".into()))?;
        let root = asset.model.as_ref().map_or(id, |model| model.id.as_str());
        match action {
            LibraryAction::Rename { name } => {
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
        let conn = self.connection.lock().expect("SQLite mutex poisoned");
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
        let mut trash = tx
            .prepare(
                "SELECT l.root_id, COALESCE(l.label,a.name), a.kind,
                    CASE WHEN a.model_id IS NULL THEN 1
                         ELSE (SELECT COUNT(*) FROM assets WHERE model_id=l.root_id) END
                 FROM library_items l JOIN assets a ON a.id=l.root_id
                 WHERE l.trashed=1 AND l.root_id>?1 ORDER BY l.root_id LIMIT 51",
            )?
            .query_map([cursor.unwrap_or("")], |row| {
                Ok(TrashEntry {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    kind: row.get(2)?,
                    versions: row.get(3)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        let next_cursor = (trash.len() > 50).then(|| trash[49].id.clone());
        trash.truncate(50);
        tx.commit()?;
        Ok(LibraryStatus {
            stored_bytes,
            trash_bytes,
            trash_count,
            trash,
            next_cursor,
        })
    }

    /// Called only by the offline CLI with the exclusive service lock. Deleting
    /// files while another importer is deduplicating them would be unsafe.
    pub fn empty_trash_exclusive(&self) -> CoreResult<u64> {
        let mut conn = self.connection.lock().expect("SQLite mutex poisoned");
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(
            "CREATE TEMP TABLE removed(id TEXT PRIMARY KEY);
            INSERT INTO removed SELECT id FROM assets WHERE COALESCE(model_id,id)
                IN (SELECT root_id FROM library_items WHERE trashed=1);",
        )?;
        let blocked: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM assets WHERE source_asset_id IN removed AND id NOT IN removed)
             OR EXISTS(SELECT 1 FROM jobs WHERE state NOT IN ('failed','cancelled','succeeded'))",
            [],
            |row| row.get(0),
        )?;
        if blocked {
            return Err(CoreError::Conflict(
                "Keep reference images used by other assets and finish or recover unfinished jobs before emptying Trash.".into(),
            ));
        }
        let files = tx
            .prepare(
                "SELECT sha256 FROM artifacts WHERE asset_id IN removed
            EXCEPT SELECT sha256 FROM artifacts WHERE asset_id NOT IN removed",
            )?
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        let paths = files
            .iter()
            .map(|hash| {
                let path = self.stored_path(hash)?;
                if !fs::symlink_metadata(&self.artifact_root)?.is_dir()
                    || !fs::symlink_metadata(path.parent().expect("hash parent"))?.is_dir()
                    || !fs::symlink_metadata(&path)?.is_file()
                {
                    return Err(CoreError::Conflict(
                        "Expected a regular stored artifact.".into(),
                    ));
                }
                Ok(path)
            })
            .collect::<CoreResult<Vec<_>>>()?;
        tx.execute_batch(
            "UPDATE jobs SET input_asset_id=NULL WHERE input_asset_id IN removed;
            DELETE FROM library_items WHERE root_id IN removed;
            DELETE FROM model_heads WHERE model_id IN removed;
            DELETE FROM artifacts WHERE asset_id IN removed;
            UPDATE assets SET source_asset_id=NULL,model_id=NULL WHERE id IN removed;
            DELETE FROM assets WHERE id IN removed;
            DROP TABLE removed;",
        )?;
        tx.commit()?;
        let mut failures = 0;
        for path in paths {
            if fs::remove_file(path).is_err() {
                failures += 1;
            }
        }
        if failures > 0 {
            return Err(CoreError::Conflict(format!(
                "Trash entries removed, but {failures} unreferenced files could not be deleted."
            )));
        }
        Ok(files.len() as u64)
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
        let connection = Connection::open_with_flags(
            backup.join("meshharbor.sqlite3"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        let store = Self {
            root: backup.into(),
            artifact_root: backup.join("artifacts"),
            staging_root: backup.join("staging"),
            connection: Mutex::new(connection),
        };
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
        fs::create_dir(&staging)?;
        let result = self.copy_snapshot(&staging).and_then(|()| {
            fs::create_dir(destination)?;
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
        let conn = self.connection.lock().expect("SQLite mutex poisoned");
        conn.execute("VACUUM INTO ?1", [db_name])?;
        drop(conn);
        let snapshot =
            Connection::open_with_flags(&db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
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
            if digest(&bytes) != hash {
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
    use serde_json::json;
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
            .import_generated_asset("image-generated.glb", &mesh, Some(&image.id), json!({}))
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
            .save_mesh_version(&source, "cleaned", &mesh, json!({}), &[])
            .unwrap();
        assert_eq!(edited.name, "image-generated-cleaned.glb");
        store.organize(&image.id, LibraryAction::Trash).unwrap();
        assert!(matches!(
            store.empty_trash_exclusive(),
            Err(CoreError::Conflict(_))
        ));
        assert!(store.read_artifact(&image.artifacts[0].id).is_ok());
        let job = store
            .create_running_job("mesh.cleanup", Some(&model.id), &json!({}))
            .unwrap();
        store.organize(&model.id, LibraryAction::Trash).unwrap();
        assert!(matches!(
            store.empty_trash_exclusive(),
            Err(CoreError::Conflict(_))
        ));
        store.finish_job(&job.id, Ok(json!({}))).unwrap();
        assert_eq!(store.empty_trash_exclusive().unwrap(), 2);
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
        assert_eq!(store.empty_trash_exclusive().unwrap(), 0);
        assert!(store.get_asset(&first.id).unwrap().is_none());
        assert_eq!(
            store.read_artifact(&copy.artifacts[0].id).unwrap().bytes,
            mesh
        );
        store.organize(&copy.id, LibraryAction::Trash).unwrap();
        assert_eq!(store.empty_trash_exclusive().unwrap(), 1);
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }
}
