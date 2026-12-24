//! Idempotent schema changes for both new libraries and existing stores.
use super::{Connection, CoreError, CoreResult, Transaction, TransactionBehavior, library};

/// Raise this only when an older MeshHarbor could misread or damage the result.
/// Additive changes that older versions ignore do not need a new number.
const SCHEMA_VERSION: i64 = 1;

pub(super) fn check_version(connection: &Connection) -> CoreResult<()> {
    let version: i64 = connection.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version > SCHEMA_VERSION {
        return Err(CoreError::Conflict(
            "This library was last opened by a newer version of MeshHarbor. Update MeshHarbor to open it.".into(),
        ));
    }
    Ok(())
}

pub(super) fn migrate(connection: &mut Connection) -> CoreResult<()> {
    check_version(connection)?;
    connection.execute_batch(
        "CREATE TABLE IF NOT EXISTS assets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('image', 'mesh')),
                mime_type TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                byte_size INTEGER NOT NULL CHECK(byte_size >= 0),
                source_asset_id TEXT REFERENCES assets(id) ON DELETE RESTRICT,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS assets_page_idx ON assets(created_at DESC,id ASC);
            DROP INDEX IF EXISTS assets_created_at_idx;
            CREATE TABLE IF NOT EXISTS artifacts (
                id TEXT PRIMARY KEY,
                asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
                kind TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                byte_size INTEGER NOT NULL CHECK(byte_size >= 0),
                mime_type TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS artifacts_asset_idx ON artifacts(asset_id, created_at);
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                operation TEXT NOT NULL,
                state TEXT NOT NULL,
                input_asset_id TEXT REFERENCES assets(id) ON DELETE RESTRICT,
                parameters_json TEXT NOT NULL,
                progress INTEGER NOT NULL DEFAULT 0 CHECK(progress BETWEEN 0 AND 100),
                result_json TEXT,
                error_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                stage TEXT
            );
            CREATE INDEX IF NOT EXISTS jobs_created_at_idx ON jobs(created_at DESC);
            CREATE INDEX IF NOT EXISTS jobs_updated_at_idx ON jobs(updated_at DESC, id DESC);
            CREATE INDEX IF NOT EXISTS runtime_by_backend_idx
                ON jobs(json_extract(parameters_json, '$.backend_id'), updated_at DESC, id DESC)
                WHERE operation GLOB 'runtime.*';
            CREATE INDEX IF NOT EXISTS jobs_active_idx ON jobs(updated_at DESC, id DESC)
                WHERE state NOT IN ('succeeded','failed','cancelled');
            CREATE TABLE IF NOT EXISTS job_steps (
                id INTEGER PRIMARY KEY,
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                state TEXT NOT NULL,
                stage TEXT,
                at TEXT NOT NULL,
                message TEXT
            );
            CREATE INDEX IF NOT EXISTS job_steps_job_idx ON job_steps(job_id, id);
            CREATE TABLE IF NOT EXISTS job_commands (
                id INTEGER PRIMARY KEY,
                step_id INTEGER NOT NULL REFERENCES job_steps(id) ON DELETE CASCADE,
                argv_json TEXT NOT NULL,
                cwd TEXT,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                outcome TEXT,
                stdout TEXT NOT NULL DEFAULT '',
                stderr TEXT NOT NULL DEFAULT '',
                truncated INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS job_commands_step_idx ON job_commands(step_id, id);",
    )?;
    let migration = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let columns = {
        let mut statement = migration.prepare("PRAGMA table_info(jobs)")?;
        statement
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<Result<Vec<_>, _>>()?
    };
    if !columns.iter().any(|column| column == "started_at") {
        migration.execute("ALTER TABLE jobs ADD COLUMN started_at TEXT", [])?;
    }
    if !columns.iter().any(|column| column == "stage") {
        migration.execute("ALTER TABLE jobs ADD COLUMN stage TEXT", [])?;
    }
    if !columns.iter().any(|column| column == "service_owner") {
        migration.execute("ALTER TABLE jobs ADD COLUMN service_owner TEXT", [])?;
    }
    for column in ["stage_done", "stage_total"] {
        if !columns.iter().any(|existing| existing == column) {
            migration.execute(&format!("ALTER TABLE jobs ADD COLUMN {column} INTEGER"), [])?;
        }
    }
    migration.execute_batch(
            "CREATE TRIGGER IF NOT EXISTS job_steps_on_insert AFTER INSERT ON jobs BEGIN
                INSERT INTO job_steps(job_id,state,stage,at) VALUES (NEW.id,NEW.state,NEW.stage,NEW.updated_at);
             END;
             CREATE TRIGGER IF NOT EXISTS job_steps_on_update AFTER UPDATE ON jobs
             WHEN OLD.state IS NOT NEW.state OR OLD.stage IS NOT NEW.stage BEGIN
                INSERT INTO job_steps(job_id,state,stage,at) VALUES
                    (NEW.id,NEW.state,CASE WHEN NEW.state='running' THEN NEW.stage END,NEW.updated_at);
             END;",
        )?;
    migrate_model_versions(&migration)?;
    // SQLite checks both child keys for every deleted asset, even after
    // purge has cleared the references. Index pre-existing stores too.
    migration.execute_batch(
        "CREATE INDEX IF NOT EXISTS jobs_input_idx ON jobs(input_asset_id);
             CREATE INDEX IF NOT EXISTS model_heads_current_idx ON model_heads(current_asset_id);",
    )?;
    migration.execute_batch(
            "CREATE TABLE IF NOT EXISTS library_items (
                root_id TEXT PRIMARY KEY REFERENCES assets(id) ON DELETE RESTRICT,
                label TEXT, trashed INTEGER NOT NULL DEFAULT 0 CHECK(trashed IN (0,1))
             );
             CREATE INDEX IF NOT EXISTS assets_cloud_task_idx ON assets(
                json_extract(metadata_json,'$.provider'), json_extract(metadata_json,'$.cloud_task_id')
             ) WHERE id=model_id AND json_extract(metadata_json,'$.cloud_task_id') IS NOT NULL;
             CREATE TABLE IF NOT EXISTS pending_artifact_deletions (sha256 TEXT PRIMARY KEY);",
        )?;
    library::migrate_model_views(&migration)?;
    migration.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    migration.commit()?;
    Ok(())
}

fn migrate_model_versions(transaction: &Transaction<'_>) -> CoreResult<()> {
    let has_model_id: bool = transaction.query_row(
        "SELECT EXISTS (SELECT 1 FROM pragma_table_info('assets') WHERE name='model_id')",
        [],
        |row| row.get(0),
    )?;
    if has_model_id {
        return Ok(());
    }
    transaction.execute_batch(
        "ALTER TABLE assets ADD COLUMN model_id TEXT REFERENCES assets(id) ON DELETE RESTRICT;
         ALTER TABLE assets ADD COLUMN model_version INTEGER CHECK(model_version > 0);
         CREATE INDEX assets_source_idx ON assets(source_asset_id);
         CREATE TABLE model_heads (
            model_id TEXT PRIMARY KEY REFERENCES assets(id) ON DELETE RESTRICT,
            current_asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT
         );
         WITH RECURSIVE lineage(asset_id, root_id) AS (
            SELECT mesh.id,mesh.id FROM assets AS mesh
            LEFT JOIN assets AS parent ON parent.id=mesh.source_asset_id
            WHERE mesh.kind='mesh' AND (parent.kind IS NULL OR parent.kind<>'mesh')
            UNION ALL
            SELECT child.id,lineage.root_id FROM lineage
            JOIN assets AS child ON child.source_asset_id=lineage.asset_id AND child.kind='mesh'
         ), numbered AS (
            SELECT lineage.asset_id,lineage.root_id,row_number() OVER (PARTITION BY lineage.root_id ORDER BY mesh.rowid) AS number
            FROM lineage JOIN assets AS mesh ON mesh.id=lineage.asset_id
         )
         UPDATE assets SET model_id=numbered.root_id,model_version=numbered.number FROM numbered WHERE assets.id=numbered.asset_id;
         CREATE UNIQUE INDEX assets_model_idx ON assets(model_id,model_version);
         INSERT INTO model_heads(model_id,current_asset_id)
         SELECT root.id,(SELECT id FROM assets WHERE model_id=root.id ORDER BY model_version DESC LIMIT 1)
         FROM assets AS root WHERE root.model_id=root.id;",
    )?;
    Ok(())
}

#[test]
fn upgrades_existing_libraries_without_scanning_children_on_asset_delete() {
    use super::{Store, tests::temp_dir};
    let root = temp_dir();
    let store = Store::open(&root).unwrap();
    store
        .connection
        .lock()
        .unwrap()
        .execute_batch("DROP INDEX jobs_input_idx; DROP INDEX model_heads_current_idx;")
        .unwrap();
    drop(store);
    let store = Store::open(&root).unwrap();
    {
        let conn = store.connection.lock().unwrap();
        let mut stmt = conn
            .prepare("EXPLAIN QUERY PLAN DELETE FROM assets WHERE id=?1")
            .unwrap();
        let plan = stmt
            .query_map(["asset"], |row| row.get::<_, String>(3))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        for index in ["jobs_input_idx", "model_heads_current_idx"] {
            assert!(plan.iter().any(|line| line.contains(index)), "{plan:?}");
        }
    }
    drop(store);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn runtime_history_uses_ordered_partial_index_on_upgrade() {
    use super::{Store, tests::temp_dir};
    let root = temp_dir();
    let store = Store::open(&root).unwrap();
    store
        .connection
        .lock()
        .unwrap()
        .execute_batch("DROP INDEX runtime_by_backend_idx")
        .unwrap();
    drop(store);
    let store = Store::open(&root).unwrap();
    {
        let conn = store.connection.lock().unwrap();
        let mut statement = conn
            .prepare(
                "EXPLAIN QUERY PLAN SELECT id FROM jobs
             WHERE operation GLOB 'runtime.*' AND json_extract(parameters_json, '$.backend_id') = ?1
             ORDER BY updated_at DESC,id DESC LIMIT 6",
            )
            .unwrap();
        let plan = statement
            .query_map(["pixal3d-mlx"], |row| row.get::<_, String>(3))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
            .join(" ");
        assert!(
            plan.contains("runtime_by_backend_idx") && !plan.contains("TEMP B-TREE"),
            "{plan}"
        );
    }
    drop(store);
    std::fs::remove_dir_all(root).unwrap();
}
