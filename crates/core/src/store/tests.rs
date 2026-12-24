use std::{
    fs,
    sync::atomic::{AtomicU64, Ordering},
};

use serde_json::json;

use super::{artifacts::MAX_STORED_ARTIFACT_BYTES, *};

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
    assert!(
        runtime
            .iter()
            .all(|job| job.parameters["backend_id"] == "test" && job.input_asset_name.is_none())
    );
    assert!(
        runtime
            .windows(2)
            .all(|pair| (&pair[0].updated_at, &pair[0].id) > (&pair[1].updated_at, &pair[1].id))
    );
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

#[test]
fn old_logs_and_records_go_but_active_and_retrievable_jobs_stay() {
    use std::time::Duration;

    const DAY: Duration = Duration::from_secs(24 * 60 * 60);
    let root = temp_dir();
    let store = Store::open(&root).unwrap();
    let job = |parameters: Value, result: Option<CoreResult<Value>>| {
        let job = store
            .create_running_job("model.generate", None, &parameters)
            .unwrap();
        let command = store
            .begin_job_command(&job.id, &["python3".into()], None)
            .unwrap();
        store
            .update_job_command_log(command, false, "some output", false)
            .unwrap();
        if let Some(result) = result {
            store.finish_job(&job.id, result).unwrap();
        }
        job.id
    };
    let log = |id: &str| {
        let command = store.job_steps(id).unwrap()[0].commands.remove(0);
        (command.argv, command.stdout, command.truncated)
    };
    let done = || Some(Ok(json!({})));
    let failed = || Some(Err(CoreError::Cancelled));
    let cloud = || json!({"provider": "p", "cloud_task_id": "task"});

    let recent = job(json!({}), done());
    let old = [
        job(json!({}), done()),
        job(json!({}), failed()),
        job(cloud(), done()),
    ];
    let retrievable = job(cloud(), failed());
    let active = job(json!({}), None);
    lock(&store.connection)
        .execute(
            "UPDATE jobs SET updated_at=updated_at-?1 WHERE id<>?2",
            params![40 * DAY.as_millis() as i64, recent],
        )
        .unwrap();

    assert_eq!(store.clear_job_logs(41 * DAY).unwrap(), 0);
    assert_eq!(store.clear_job_logs(30 * DAY).unwrap(), 4);
    assert_eq!(store.clear_job_logs(30 * DAY).unwrap(), 0);
    for id in old.iter().chain([&retrievable]) {
        assert_eq!(log(id), (vec!["python3".into()], String::new(), true));
    }
    for id in [&recent, &active] {
        assert_eq!(log(id).1, "some output");
    }

    let expected = JobHistoryPrune {
        jobs: 3,
        kept_cloud_jobs: 1,
    };
    let none = store.prune_job_history(41 * DAY, true).unwrap();
    assert_eq!((none.jobs, none.kept_cloud_jobs), (0, 0));
    assert_eq!(store.prune_job_history(30 * DAY, false).unwrap(), expected);
    assert!(store.get_job(&old[0]).unwrap().is_some(), "only a preview");
    assert_eq!(store.prune_job_history(30 * DAY, true).unwrap(), expected);
    for id in &old {
        assert!(store.get_job(id).unwrap().is_none());
    }
    for id in [&recent, &retrievable, &active] {
        assert!(store.get_job(id).unwrap().is_some());
    }
    let orphans: i64 = lock(&store.connection)
        .query_row(
            "SELECT COUNT(*) FROM job_steps WHERE job_id NOT IN (SELECT id FROM jobs)",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(orphans, 0);
    // An age before the epoch means everything is recent.
    assert_eq!(store.clear_job_logs(Duration::MAX).unwrap(), 0);
    drop(store);
    fs::remove_dir_all(root).unwrap();
}
