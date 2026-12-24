//! Fetching an existing task is distinct from paid submission. A recovery never
//! uploads an input, recreates a task, or starts a missing conversion.
use super::*;
use meshharbor_core::{Artifact, Job};

pub(super) enum Attempt {
    Submitted(Option<Duration>),
    Recover,
}

pub(super) struct Collection<'a> {
    pub(super) core: &'a OperationCore,
    pub(super) job: &'a str,
    pub(super) model: &'a Model,
    pub(super) options: &'a Options,
    pub(super) source: Option<&'a str>,
    pub(super) task: &'a str,
    pub(super) name: String,
    pub(super) conversion: Option<String>,
}

pub(super) fn primary_format(provider: Provider, options: &Options) -> OutputFormat {
    if provider == Provider::Tripo && native_tripo_fbx(output_format(options), options) {
        OutputFormat::Fbx
    } else {
        OutputFormat::Glb
    }
}

impl Collection<'_> {
    pub(super) async fn collect(
        mut self,
        client: &CloudClient,
        attempt: Attempt,
        started: Instant,
    ) -> CoreResult<Value> {
        check_cancellation(self.core, self.job).await?;
        client.check_connection(self.core).await?;
        let provider = client.provider;
        let format = output_format(self.options);
        let primary = primary_format(provider, self.options);
        let key = match provider {
            Provider::Tripo => "tripo",
            Provider::Meshy => "meshy",
        };
        let task = self.task.to_owned();
        let existing = stored(self.core, self.job, move |store, _| {
            store.cloud_asset(key, &task)
        })
        .await?;
        let mut output = None;
        let asset = if let Some(asset) = existing {
            if asset.metadata["backend"] != self.model.backend
                || asset.metadata["output_format"] != json!(format)
            {
                return Err(CoreError::Conflict(
                    "This task already belongs to a different stored model.".into(),
                ));
            }
            let file = asset
                .artifacts
                .iter()
                .find(|a| {
                    a.kind == "derived"
                        && a.sha256 == asset.sha256
                        && a.byte_size == asset.byte_size
                        && a.mime_type == asset.mime_type
                })
                .ok_or_else(|| {
                    CoreError::Conflict("Stored model has no matching primary artifact.".into())
                })?;
            if !self.verified(file).await? {
                let (files, bytes) = self.fetch_primary(client, None).await?;
                self.restore(file, bytes).await?;
                output = Some(files);
            }
            if self.conversion.is_none() {
                self.conversion = asset.metadata["cloud_conversion_task_id"]
                    .as_str()
                    .filter(|id| valid_id(id))
                    .map(str::to_owned);
            }
            asset
        } else {
            let delay = match attempt {
                Attempt::Submitted(delay) => delay,
                Attempt::Recover => None,
            };
            let (files, bytes) = self.fetch_primary(client, delay).await?;
            output = Some(files);
            let metadata = json!({
                "operation":MODEL_GENERATION_OPERATION, "input_mode":if self.source.is_some() {"image"} else {"text"},
                "backend":self.model.backend, "provider":provider, "model":self.model.version,
                "cloud_task_id":self.task, "output_format":format,
                "cloud_conversion_task_id":self.conversion, "elapsed_ms":started.elapsed().as_millis(),
            });
            let (core, job, name, source) = (
                self.core.clone(),
                self.job.to_owned(),
                self.name.clone(),
                self.source.map(str::to_owned),
            );
            tokio::task::spawn_blocking(move || {
                core.commit_cloud_generation_for_job(
                    &job,
                    &name,
                    &bytes,
                    source.as_deref(),
                    metadata,
                )
            })
            .await
            .map_err(|_| provider.error("Could not save the generated model."))??
        };

        let mut result = json!({
            "asset_id":asset.id, "backend_id":self.model.backend, "provider":provider,
            "model":self.model.version, "cloud_task_id":self.task, "output_format":format,
        });
        if format != primary {
            match self.attach_export(client, &asset, output, attempt).await {
                Ok(()) => {}
                Err(CoreError::Cancelled) => return Err(CoreError::Cancelled),
                Err(error) => {
                    result["export_warning"] = json!(format!(
                        "The GLB is saved. {} export is unavailable: {error}",
                        format.extension().to_ascii_uppercase()
                    ));
                }
            }
        }
        result["cloud_conversion_task_id"] = json!(self.conversion);
        result["elapsed_ms"] = json!(started.elapsed().as_millis());
        Ok(result)
    }

    async fn fetch_primary(
        &self,
        client: &CloudClient,
        delay: Option<Duration>,
    ) -> CoreResult<(Value, Vec<u8>)> {
        set_stage(self.core, self.job, "wait_for_cloud_task").await?;
        let files = while_active(self.core, self.job, client.poll(self.task, delay)).await?;
        let url = client.download_url(match client.provider {
            Provider::Tripo => &files["model_url"],
            Provider::Meshy => &files["model_urls"]["glb"],
        })?;
        set_stage(self.core, self.job, "download_cloud_model").await?;
        let bytes =
            while_active(self.core, self.job, client.download(url, MAX_ASSET_BYTES)).await?;
        Ok((files, bytes))
    }

    async fn verified(&self, file: &Artifact) -> CoreResult<bool> {
        let (core, file) = (self.core.clone(), file.clone());
        let present =
            tokio::task::spawn_blocking(move || core.store().verify_stored_artifact(&file))
                .await
                .map_err(|_| CoreError::Conflict("Could not verify stored artifact.".into()))??;
        check_cancellation(self.core, self.job).await?;
        Ok(present)
    }

    async fn restore(&self, file: &Artifact, bytes: Vec<u8>) -> CoreResult<()> {
        let (core, job, file) = (self.core.clone(), self.job.to_owned(), file.clone());
        tokio::task::spawn_blocking(move || {
            ensure_active(core.store(), &job)?;
            core.store().restore_missing_artifact(&file, &bytes)
        })
        .await
        .map_err(|_| CoreError::Conflict("Could not restore stored artifact.".into()))?
    }

    async fn attach_export(
        &mut self,
        client: &CloudClient,
        asset: &Asset,
        output: Option<Value>,
        attempt: Attempt,
    ) -> CoreResult<()> {
        check_cancellation(self.core, self.job).await?;
        client.check_connection(self.core).await?;
        let format = output_format(self.options);
        let existing = asset.artifacts.iter().find(|a| a.kind == "cloud_export");
        let attempt = if let Some(file) = existing {
            if self.verified(file).await? {
                return Ok(());
            }
            Attempt::Recover
        } else {
            attempt
        };
        let limit = MAX_ASSET_BYTES
            .checked_sub(asset.byte_size as usize)
            .filter(|size| *size > 0)
            .ok_or_else(|| {
                client
                    .provider
                    .error("No space left in this model's export budget.")
            })?;
        let data = match client.provider {
            Provider::Meshy => {
                set_stage(self.core, self.job, "download_cloud_export").await?;
                let files = match output {
                    Some(files) => files,
                    None => while_active(self.core, self.job, client.poll(self.task, None)).await?,
                };
                while_active(
                    self.core,
                    self.job,
                    client.meshy_export(&files, format, limit),
                )
                .await?
            }
            Provider::Tripo => {
                let (id, delay) = match attempt {
                    Attempt::Recover => {
                        let missing = "No conversion ID was saved. Use Convert & export locally; no paid conversion was submitted.";
                        let id = self
                            .conversion
                            .clone()
                            .ok_or_else(|| client.provider.error(missing))?;
                        (id, None)
                    }
                    Attempt::Submitted(_) => {
                        set_stage(self.core, self.job, "submit_cloud_conversion").await?;
                        let mut args = Options::from([
                            ("input".into(), json!(self.task)),
                            (
                                "format".into(),
                                json!(format.extension().to_ascii_uppercase()),
                            ),
                        ]);
                        if let Some(orientation) = self.options.get("export_orientation") {
                            args.insert("export_orientation".into(), orientation.clone());
                        }
                        check_cancellation(self.core, self.job).await?;
                        let (id, delay) = client.submit_task("/models/convert", &args).await?;
                        self.conversion = Some(id.clone());
                        let accepted = id.clone();
                        stored(self.core, self.job, move |store, job| {
                            store.record_cloud_conversion_task(job, &accepted)
                        })
                        .await?;
                        (id, delay)
                    }
                };
                set_stage(self.core, self.job, "wait_for_cloud_conversion").await?;
                let converted = while_active(self.core, self.job, client.poll(&id, delay)).await?;
                let url = client.download_url(&converted["model_url"])?;
                set_stage(self.core, self.job, "download_cloud_export").await?;
                while_active(self.core, self.job, client.download(url, limit)).await?
            }
        };
        if let Some(file) = existing {
            return self.restore(file, data).await;
        }
        let (core, job, asset_id) = (self.core.clone(), self.job.to_owned(), asset.id.clone());
        tokio::task::spawn_blocking(move || {
            core.store()
                .attach_cloud_export(&job, &asset_id, format.delivered_mime(&data), &data)
        })
        .await
        .map_err(|_| client.provider.error("Could not save the export."))?
    }
}

pub(super) struct Recovery {
    model: &'static Model,
    task: String,
    conversion: Option<String>,
    options: Options,
    name: String,
}

impl Recovery {
    pub(super) fn from_job(saved: &Job) -> CoreResult<Self> {
        let invalid = || {
            CoreError::Conflict(
                "Select a finished cloud job with a recorded provider task ID.".into(),
            )
        };
        if saved.operation != MODEL_GENERATION_OPERATION || !saved.state.is_terminal() {
            return Err(invalid());
        }
        let p = &saved.parameters;
        let model = p["backend_id"]
            .as_str()
            .and_then(Model::for_backend)
            .ok_or_else(invalid)?;
        if p["provider"] != json!(model.provider) {
            return Err(invalid());
        }
        let task = p["cloud_task_id"]
            .as_str()
            .filter(|id| valid_id(id))
            .ok_or_else(invalid)?
            .to_owned();
        let conversion = p["cloud_conversion_task_id"].as_str().map(str::to_owned);
        if conversion.as_deref().is_some_and(|id| !valid_id(id)) {
            return Err(invalid());
        }
        let options = p
            .get("tuning")
            .cloned()
            .map(serde_json::from_value::<Options>)
            .transpose()?
            .unwrap_or_default();
        let input = saved.input_asset_name.as_deref().unwrap_or(&model.backend);
        let name = meshharbor_core::output_filename(
            input,
            "generated",
            primary_format(model.provider, &options).extension(),
        )?;
        Ok(Self {
            model,
            task,
            conversion,
            options,
            name,
        })
    }

    pub(super) async fn run(
        self,
        client: &CloudClient,
        core: &OperationCore,
        job: &Job,
    ) -> CoreResult<Value> {
        Collection {
            core,
            job: &job.id,
            model: self.model,
            options: &self.options,
            source: job.input_asset_id.as_deref(),
            task: &self.task,
            name: self.name,
            conversion: self.conversion,
        }
        .collect(client, Attempt::Recover, Instant::now())
        .await
    }
}

pub(crate) async fn recover(
    State(state): State<AppState>,
    RoutePath(id): RoutePath<String>,
) -> Result<(StatusCode, Json<Job>), ApiError> {
    let job = blocking(move || start_recovery(state, &id)).await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

fn start_recovery(state: AppState, id: &str) -> CoreResult<Job> {
    let saved = crate::job_api::read_job_record(&state.core, id)?;
    let recovery = Recovery::from_job(&saved)?;
    let provider = recovery.model.provider;
    let key = provider
        .read_key(state.core.store().root())?
        .ok_or_else(|| provider.error("Reconnect the provider in Settings first."))?;
    let client = CloudClient::new(provider, key)?;
    let mut parameters = saved.parameters;
    parameters["recovery_of"] = json!(id);
    let (job, reserved) = state.scheduler.submit(
        state.core.store(),
        MODEL_GENERATION_OPERATION,
        saved.input_asset_id.as_deref(),
        &parameters,
    )?;
    let worker = job.clone();
    tokio::spawn(async move {
        let Some(_permit) = state
            .scheduler
            .start(state.core.store(), &worker.id, reserved)
            .await
        else {
            return;
        };
        let result = recovery.run(&client, &state.core, &worker).await;
        crate::job_api::finish_job(&state.core, &worker.id, Ok(result));
    });
    Ok(job)
}
