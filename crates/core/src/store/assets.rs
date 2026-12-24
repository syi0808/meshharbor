//! Imported images and models, and the versions of each model.
use super::*;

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

impl Store {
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

    /// Save an edited picture as a new asset that points to its source.
    pub(crate) fn save_derived_image(
        &self,
        source: &Asset,
        suffix: &str,
        png: &[u8],
        metadata: Value,
        job: Option<AssetJob<'_>>,
    ) -> CoreResult<Asset> {
        let name = output_filename(&source.name, suffix, "png")?;
        let descriptor = inspect_asset(&name, png)?;
        self.save_asset(
            (SavedName::Exact(name), png, descriptor),
            Some(&source.id),
            // Generation reads this artifact of an image.
            "source",
            metadata,
            SaveExtras {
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

    pub fn get_asset(&self, id: &str) -> CoreResult<Option<Asset>> {
        let conn = self.writer();
        Self::read_asset(&conn, id)
    }

    pub(super) fn read_asset(conn: &Connection, id: &str) -> CoreResult<Option<Asset>> {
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
}

fn cloud_asset_id(conn: &Connection, provider: &str, task: &str) -> CoreResult<Option<String>> {
    Ok(conn.query_row(
        "SELECT id FROM assets WHERE id=model_id AND json_extract(metadata_json,'$.provider')=?1
        AND json_extract(metadata_json,'$.cloud_task_id')=?2 LIMIT 1",
        params![provider, task], |row| row.get(0)).optional()?)
}

pub(super) const MAX_FILENAME_BYTES: usize = 240;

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
